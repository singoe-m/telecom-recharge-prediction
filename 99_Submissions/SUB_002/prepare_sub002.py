"""Evaluación única de tres finalistas, selección y preparación local de SUB_002.

Sin argumentos prepara una vez; --verify verifica sin entrenar ni evaluar test.
Este programa no contiene operaciones de envío a Kaggle.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import warnings
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MANIFEST = OUT / 'submission_manifest.json'
COMPARISON = ROOT / '07_Optimizacion_de_modelos/00_resultados/FINALISTAS_20261124_235735_400995'
SUB001 = ROOT / '99_Submissions/SUB_001'
EXPECTED = {'xgboost_paralelo': 'XGBP_06', 'catboost': 'CAT_07', 'lightgbm': 'LGB_06'}
PACKAGES = {'xgboost_paralelo': 'xgboost', 'catboost': 'catboost', 'lightgbm': 'lightgbm'}
CLASSES = {'xgboost_paralelo': XGBClassifier, 'catboost': CatBoostClassifier, 'lightgbm': LGBMClassifier}
ATOL, RTOL = 1e-12, 0.0


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def safe(value):
    if isinstance(value, dict):
        return {str(key): safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def new_json(path, content):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(safe(content), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def checkpoint(manifest):
    manifest['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
    manifest['artifacts'] = {relative(path): {'sha256': digest(path), 'bytes': path.stat().st_size}
        for path in sorted(OUT.rglob('*')) if path.is_file() and path != MANIFEST
        and '__pycache__' not in path.parts and not path.name.endswith('.tmp')}
    temp = OUT / 'submission_manifest.json.tmp'
    temp.write_text(json.dumps(safe(manifest), ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(MANIFEST)


def devices(value):
    if isinstance(value, dict):
        return [str(item) for key, item in value.items() if key == 'device'] + [
            found for item in value.values() for found in devices(item)]
    if isinstance(value, list):
        return [found for item in value for found in devices(item)]
    return []


def resolved_model(model, family):
    if family == 'xgboost_paralelo':
        params = json.loads(model.get_booster().save_config())
        actual = devices(params)
        assert any(item.startswith('cuda') for item in actual), actual
        rounds = int(model.get_booster().num_boosted_rounds())
        return {'device': ','.join(actual), 'rounds': rounds,
                'trees': rounds * int(model.get_params()['num_parallel_tree']), 'parameters': params}
    if family == 'catboost':
        params = model.get_all_params()
        assert params['task_type'] == 'CPU'
        return {'device': 'CPU', 'rounds': int(model.tree_count_),
                'trees': int(model.tree_count_), 'parameters': params}
    params = model.booster_.params.copy()
    assert params['device_type'] == 'cpu'
    return {'device': 'cpu', 'rounds': int(model.n_estimators_),
            'trees': int(model.booster_.num_trees()), 'parameters': params}


def positive_probabilities(model, frame, features):
    assert set(model.classes_) == {0, 1}
    positive = int(np.flatnonzero(model.classes_ == 1)[0])
    p = np.asarray(model.predict_proba(frame[features])[:, positive], dtype=np.float64)
    assert p.shape == (len(frame),) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    return p


def fitted_feature_names(model, family):
    return list(model.feature_names_ if family == 'catboost' else model.feature_names_in_)


def verify_sources(manifest):
    for name, item in manifest['sources'].items():
        assert digest(ROOT / item['path']) == item['sha256'], name
    for rel, expected in manifest['sub001_preserved_sha256'].items():
        assert digest(ROOT / rel) == expected, rel


def verify_prepared():
    manifest = read_json(MANIFEST)
    assert manifest['status'] == 'ready_to_submit'
    assert manifest['test_evaluation_count'] == 3 and manifest['kaggle']['attempt_count'] == 0
    verify_sources(manifest)
    for rel, item in manifest['artifacts'].items():
        assert digest(ROOT / rel) == item['sha256'], rel
    schema = read_json(OUT / 'feature_schema.json')
    config = read_json(OUT / 'training_config.json')
    model = joblib.load(OUT / 'final_model.joblib')
    assert safe(model.get_params(deep=True)) == config['effective_parameters']
    val = pd.read_csv(ROOT / manifest['sources']['kaggle_val']['path'])
    csv = pd.read_csv(OUT / 'SUB_002.csv')
    assert len(csv) == schema['expected_submission_rows'] == len(val)
    assert list(csv.columns) == schema['submission_columns']
    assert csv[schema['id_column']].equals(val[schema['id_column']])
    p = positive_probabilities(model, val, schema['features'])
    np.testing.assert_allclose(p, csv[schema['target']].to_numpy(), atol=ATOL, rtol=RTOL)
    print(json.dumps({'status': manifest['status'], 'winner': manifest['selected_configuration'],
        'rows': len(csv), 'max_absolute_difference': float(np.max(np.abs(p - csv[schema['target']]))),
        'test_re_evaluated': False, 'kaggle_attempt_count': 0}, ensure_ascii=True), flush=True)


def prepare():
    if MANIFEST.exists() or any(OUT.glob('*.joblib')) or (OUT / 'models_test').exists():
        raise RuntimeError('SUB_002 ya se inició. No repetir evaluaciones; revisar el manifiesto o usar --verify si está lista.')
    comparison_path = COMPARISON / 'comparison_manifest.json'
    comparison = read_json(comparison_path)
    assert comparison['model_fitting_performed'] is False and comparison['holdout_used'] is False
    assert comparison['cv'] == {'type': 'StratifiedKFold', 'n_splits': 5, 'shuffle': True, 'random_state': 42}
    for name, expected in comparison['artifact_hashes'].items():
        assert digest(COMPARISON / name) == expected, name
    models = [deepcopy(item) for item in comparison['models'] if item['role'] == 'finalista_seleccionado']
    assert len(models) == 3 and {item['family']: item['configuration'] for item in models} == EXPECTED
    for name in ['numpy', 'pandas', 'scikit-learn']:
        assert version(name) == comparison['versions'][name]
    assert platform.python_version() == comparison['versions']['python'] == '3.13.3'

    source_paths = {
        'train_local': ROOT / '00_data/split_80_20/train.csv',
        'test_local': ROOT / '00_data/split_80_20/test.csv',
        'train_original': ROOT / '00_data/raw/train.csv',
        'kaggle_val': ROOT / '00_data/split_80_20/val.csv',
        'kaggle_test_original': ROOT / '00_data/raw/test.csv',
        'sample_submission': ROOT / '00_data/raw/submission.csv',
        'split_metadata': ROOT / '00_data/split_80_20/split_metadata.json',
        'comparison_manifest': comparison_path,
        'comparison_provenance': COMPARISON / 'procedencia.json',
        'comparison_summary': COMPARISON / 'comparacion_general.csv',
        'source_schema': SUB001 / 'feature_schema.json',
        'preparation_code': Path(__file__).resolve(),
    }
    templates, candidate_records = {}, {}
    cv_summary = pd.read_csv(COMPARISON / 'comparacion_general.csv').set_index('modelo')
    for candidate in models:
        family, name = candidate['family'], candidate['configuration']
        origin = comparison['source_searches'][family]
        parent_path = ROOT / origin['source_manifest']
        assert digest(parent_path) == origin['source_manifest_sha256']
        parent = read_json(parent_path)
        selection_path = parent_path.parent / 'seleccion.json'
        assert digest(selection_path) == origin['source_selection_sha256']
        assert digest(selection_path) == parent['artifact_hashes']['seleccion.json']
        selection = read_json(selection_path)
        assert selection['selected_configuration'] == name
        assert selection['selected_parameters'] == candidate['parameters']
        assert selection['source_train_sha256'] == comparison['source_train_sha256']
        assert version(PACKAGES[family]) == parent['versions'][PACKAGES[family]]
        source_paths[family + '_selection'] = selection_path
        source_paths[family + '_manifest'] = parent_path
        params = deepcopy(candidate['parameters'])
        if family == 'xgboost_paralelo' and params.get('missing') == 'nan':
            params['missing'] = np.nan
        template = CLASSES[family](**params)
        assert type(template).__name__ == candidate['estimator']
        templates[name] = template
        candidate_records[name] = {**candidate, 'cv_auc_mean': float(cv_summary.loc[candidate['modelo'], 'auc_cv_media']),
            'cv_auc_std': float(cv_summary.loc[candidate['modelo'], 'auc_cv_std']),
            'source_selection': relative(selection_path), 'fit_status': 'pending', 'test_status': 'pending'}
    metadata = read_json(source_paths['split_metadata'])
    for filename in ['train.csv', 'test.csv', 'val.csv']:
        assert digest(ROOT / '00_data/split_80_20' / filename) == metadata['outputs_sha256'][filename]
    assert digest(source_paths['train_original']) == metadata['sources_sha256']['train.csv']
    assert digest(source_paths['sample_submission']) == metadata['sources_sha256']['submission.csv']
    assert digest(source_paths['kaggle_val']) == digest(source_paths['kaggle_test_original'])
    assert digest(source_paths['train_local']) == comparison['source_train_sha256']
    schema = read_json(source_paths['source_schema'])
    features, target, id_col = schema['features'], schema['target'], schema['id_column']
    assert features == comparison['features'] and len(features) == 14
    preserved = {relative(path): digest(path) for path in SUB001.rglob('*')
                 if path.is_file() and '__pycache__' not in path.parts}

    # Plan fijado antes de leer las etiquetas del test en este procedimiento.
    plan = {'candidates': candidate_records, 'training_source': relative(source_paths['train_local']),
        'test_source': relative(source_paths['test_local']), 'selection_rule':
        'max test ROC AUC; exact ties: min log loss, min Brier, then configuration ID',
        'test_used_for_model_selection': True, 'independent_final_evaluation': False,
        'prior_test_exposure': 'SUB_001 evaluation and EDA on the original labeled data before the split',
        'hyperparameter_optimization': False, 'cv_repeated': False,
        'early_stopping': False, 'test_evaluations_per_candidate': 1,
        'full_training_after_selection': 'new clone of selected configuration; all 146304 labeled rows',
        'kaggle_submission_authorized_in_this_procedure': False}
    environment = {'python': platform.python_version(), 'executable': relative(Path(sys.executable)),
        'platform': platform.platform(), 'dependencies': {name: version(name) for name in
            ['numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib', 'xgboost', 'catboost', 'lightgbm']}}
    manifest = {'submission_id': 'SUB_002', 'status': 'plan_fixed',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'created_at_lima': datetime.now(ZoneInfo('America/Lima')).isoformat(),
        'competition': 'desafio-de-programacion-2026-2',
        'source_git_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
        'sources': {key: {'path': relative(path), 'sha256': digest(path)} for key, path in source_paths.items()},
        'sub001_preserved_sha256': preserved, 'candidates': candidate_records,
        'test_evaluation_count': 0, 'test_used_for_selection': True,
        'independent_final_evaluation': False,
        'kaggle': {'attempt_count': 0, 'status': 'not_submitted', 'ref': None, 'public_score': None}}
    new_json(OUT / 'evaluation_plan.json', plan)
    new_json(OUT / 'environment.json', environment)
    new_json(OUT / 'feature_schema.json', schema)
    checkpoint(manifest)

    try:
        train = pd.read_csv(source_paths['train_local'])
        test = pd.read_csv(source_paths['test_local'])
        assert (len(train), len(test)) == (117043, 29261)
        assert list(train.columns) == list(test.columns)
        assert [col for col in train.columns if col not in [id_col, target]] == features
        assert set(train[id_col]).isdisjoint(test[id_col])
        for frame in [train, test]:
            assert frame[id_col].notna().all() and frame[id_col].is_unique
            assert frame[target].notna().all() and set(frame[target].unique()) == {0, 1}
            assert np.isfinite(frame[features].to_numpy(dtype=float)).all()
        new_json(OUT / 'test_context.json', {'rows': len(test),
            'positive_count': int(test[target].eq(1).sum()), 'negative_count': int(test[target].eq(0).sum()),
            'prevalence': float(test[target].mean()), 'role': 'selection among three fixed finalists'})
        models_dir = OUT / 'models_test'
        predictions_dir = OUT / 'predictions_test'
        models_dir.mkdir()
        predictions_dir.mkdir()
        results = []
        warning_records = []
        probabilities = {}
        for candidate in models:
            name, family = candidate['configuration'], candidate['family']
            estimator = clone(templates[name])
            manifest['status'] = 'candidate_fit_started'
            manifest['candidates'][name]['fit_status'] = 'started'
            checkpoint(manifest)
            print('Training', name, '|', family, flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                start = perf_counter()
                estimator.fit(train[features], train[target])
                fit_seconds = perf_counter() - start
                effective = resolved_model(estimator, family)
                assert fitted_feature_names(estimator, family) == features
                assert safe(estimator.get_params(deep=True)) == safe(templates[name].get_params(deep=True))
                joblib.dump(estimator, models_dir / (name + '.joblib'), compress=3)
                manifest['candidates'][name]['fit_status'] = 'complete'
                manifest['candidates'][name]['test_status'] = 'started'
                manifest['status'] = 'candidate_test_started'
                checkpoint(manifest)
                start = perf_counter()
                p = positive_probabilities(estimator, test, features)
                predict_seconds = perf_counter() - start
            for item in caught:
                warning_records.append({'configuration': name, 'stage': 'test_fit_or_prediction',
                    'type': item.category.__name__, 'message': str(item.message)})
            pd.DataFrame({id_col: test[id_col], target: test[target], 'probability': p}).to_csv(
                predictions_dir / (name + '.csv'), index=False, float_format='%.17g', mode='x')
            record = {'configuration': name, 'family': family, 'train_rows': len(train), 'test_rows': len(test),
                'cv_auc_mean': candidate_records[name]['cv_auc_mean'],
                'test_auc': float(roc_auc_score(test[target], p)),
                'test_log_loss': float(log_loss(test[target], p, labels=[0, 1])),
                'test_brier': float(np.mean((p - test[target].to_numpy())**2)),
                'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
                'actual_device': effective['device'], 'rounds': effective['rounds'], 'trees': effective['trees'],
                'evaluation_count': 1, 'effective_model': effective,
                'model': relative(models_dir / (name + '.joblib'))}
            record['test_minus_cv_auc'] = record['test_auc'] - record['cv_auc_mean']
            new_json(OUT / (name + '_test_metrics.json'), record)
            results.append(record)
            probabilities[name] = p
            manifest['test_evaluation_count'] += 1
            manifest['candidates'][name].update(test_status='complete', metrics=record)
            manifest['status'] = 'candidate_evaluated'
            checkpoint(manifest)
            print(f'{name}: test AUC={record["test_auc"]:.12f}', flush=True)
            del estimator

        assert len(results) == manifest['test_evaluation_count'] == 3
        ranked = sorted(results, key=lambda item: (-item['test_auc'], item['test_log_loss'],
                                                  item['test_brier'], item['configuration']))
        winner = ranked[0]
        name, family = winner['configuration'], winner['family']
        metrics = {'test_results': [{key: value for key, value in item.items() if key != 'effective_model'} for item in ranked],
            'selected_configuration': name, 'selection_rule': plan['selection_rule'],
            'test_used_for_selection': True, 'independent_final_evaluation': False}
        new_json(OUT / 'metrics.json', metrics)
        new_json(OUT / 'selection.json', {'selected_configuration': name, 'family': family,
            'parameters': candidate_records[name]['parameters'], 'test_auc': winner['test_auc'],
            'cv_auc_mean': winner['cv_auc_mean'], 'selection_rule': plan['selection_rule'],
            'selection_data': relative(source_paths['test_local']), 'test_used_for_selection': True,
            'independent_final_evaluation': False})
        test_predictions = test[[id_col, target]].copy()
        for key, values in probabilities.items():
            test_predictions[key] = values
        test_predictions.to_csv(OUT / 'test_predictions.csv', index=False, float_format='%.17g', mode='x')
        manifest['selected_configuration'] = name
        manifest['selected_family'] = family
        manifest['selected_test_auc'] = winner['test_auc']
        manifest['status'] = 'selection_complete'
        checkpoint(manifest)
        print('Selected:', name, '| test AUC:', winner['test_auc'], flush=True)

        original = pd.read_csv(source_paths['train_original'])
        val = pd.read_csv(source_paths['kaggle_val'])
        sample = pd.read_csv(source_paths['sample_submission'])
        assert (len(original), len(val), len(sample)) == (146304, 62702, 62702)
        assert list(original.columns) == list(train.columns)
        assert list(val.columns) == [id_col, *features] and target not in val
        assert list(sample.columns) == [id_col, target] and sample[id_col].equals(val[id_col])
        for frame in [original, val]:
            assert frame[id_col].notna().all() and frame[id_col].is_unique
            assert np.isfinite(frame[features].to_numpy(dtype=float)).all()
        assert set(original[id_col]).isdisjoint(val[id_col])
        pd.testing.assert_frame_equal(pd.concat([train, test]).set_index(id_col).sort_index(),
            original.set_index(id_col).sort_index(), check_exact=False, rtol=1e-12, atol=1e-12)
        final = clone(templates[name])
        manifest['status'] = 'final_fit_started'
        checkpoint(manifest)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            start = perf_counter()
            final.fit(original[features], original[target])
            final_seconds = perf_counter() - start
            final_effective = resolved_model(final, family)
            assert safe(final.get_params(deep=True)) == safe(templates[name].get_params(deep=True))
            assert fitted_feature_names(final, family) == features
            joblib.dump(final, OUT / 'final_model.joblib', compress=3)
            p = positive_probabilities(final, val, features)
            restored = joblib.load(OUT / 'final_model.joblib')
            reproduced = positive_probabilities(restored, val, features)
        for item in caught:
            warning_records.append({'configuration': name, 'stage': 'final_fit_or_reproduction',
                'type': item.category.__name__, 'message': str(item.message)})
        np.testing.assert_allclose(reproduced, p, atol=ATOL, rtol=RTOL)
        submission = pd.DataFrame({id_col: val[id_col], target: p})
        assert list(submission.columns) == schema['submission_columns']
        assert submission[id_col].equals(sample[id_col]) and submission[target].nunique() > 2
        submission.to_csv(OUT / 'SUB_002.csv', index=False, float_format='%.17g', encoding='utf-8', mode='x')
        saved = pd.read_csv(OUT / 'SUB_002.csv')
        assert saved[id_col].equals(val[id_col]) and saved.notna().all().all()
        assert saved[target].between(0, 1).all()
        np.testing.assert_allclose(reproduced, saved[target].to_numpy(), atol=ATOL, rtol=RTOL)
        new_json(OUT / 'training_config.json', {'selected_configuration': name, 'family': family,
            'estimator': type(final).__name__, 'parameters_from_selection': candidate_records[name]['parameters'],
            'effective_parameters': final.get_params(deep=True), 'resolved_final_model': final_effective,
            'test_training_rows': len(train), 'final_training_rows': len(original),
            'final_fit_seconds': final_seconds, 'final_model_trained_after_selection': True,
            'test_used_for_selection': True, 'independent_final_evaluation': False,
            'prediction_reproducibility_tolerance': {'atol': ATOL, 'rtol': RTOL}})
        new_json(OUT / 'warnings.json', warning_records)
        reproducibility = {'passed': True, 'rows': len(saved), 'atol': ATOL, 'rtol': RTOL,
            'max_absolute_difference': float(np.max(np.abs(reproduced - saved[target].to_numpy()))),
            'model': relative(OUT / 'final_model.joblib'), 'csv': relative(OUT / 'SUB_002.csv')}
        new_json(OUT / 'reproducibility.json', reproducibility)
        verify_sources(manifest)
        manifest.update(status='ready_to_submit', submission_csv=relative(OUT / 'SUB_002.csv'),
            final_model=relative(OUT / 'final_model.joblib'), final_training_rows=len(original),
            submission_rows=len(saved), final_fit_seconds=final_seconds, reproducibility=reproducibility,
            checks={'original_equals_split_union': True, 'train_test_disjoint': True,
                    'original_disjoint_from_kaggle': True, 'source_hashes_unchanged': True,
                    'sub001_unchanged': True, 'csv_format_valid': True, 'csv_matches_persisted_model': True,
                    'selected_test_auc_above_080': winner['test_auc'] > 0.80})
        checkpoint(manifest)
        print(json.dumps({'status': manifest['status'], 'winner': name, 'family': family,
            'test_auc': winner['test_auc'], 'rows': len(saved), 'csv': relative(OUT / 'SUB_002.csv'),
            'reproduction_max_delta': reproducibility['max_absolute_difference'],
            'kaggle_attempt_count': 0}, ensure_ascii=True), flush=True)
    except Exception as error:
        manifest['status'] = 'preparation_failed_requires_inspection'
        manifest['error'] = {'type': type(error).__name__, 'message': str(error)}
        checkpoint(manifest)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='Verificar artefactos y reproducción sin entrenar ni evaluar test.')
    args = parser.parse_args()
    if args.verify:
        verify_prepared()
    else:
        prepare()
