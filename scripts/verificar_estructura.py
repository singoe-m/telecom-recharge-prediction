"""Verificación de lectura: integridad, rutas, OOF y reproducción sin entrenar.

Desde la raíz: python scripts/verificar_estructura.py
No escribe datos ni informes. --informe permite guardar el resultado estructural.
Requiere los artefactos locales excluidos de Git; no ejecuta notebooks ni scripts de envío.
"""
import argparse
import ast
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / '00_trazabilidad/20261124_refactor_estructural'
sys.dont_write_bytecode = True


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    import joblib
    import numpy as np
    import pandas as pd
    import nbformat
    from sklearn.metrics import roc_auc_score, log_loss
    from sklearn.model_selection import StratifiedKFold

    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'training_performed': False, 'holdout_evaluated': False,
              'new_submission': False, 'full_training_reproducibility_claimed': False}
    initial = load_json(TRACE / 'inventario_inicial.json')
    migration = load_json(TRACE / 'migracion.json')
    moves = {item['old']: item['new'] for item in migration['moves']}
    allowed = {'README.md', *migration['manifests_updated'], *moves}
    base_record = ROOT / '00_trazabilidad/20261124_base_git.json'
    approved = load_json(base_record).get('approved_non_scientific_changes', {}) if base_record.exists() else {}
    assert set(approved).issubset({'requirements.txt'})
    allowed.update(approved)
    unchanged, changed = [], []
    for item in initial['files']:
        path = ROOT / moves.get(item['path'], item['path'])
        assert path.is_file(), f'Falta {path}'
        if digest(path) == item['sha256']:
            unchanged.append(item['path'])
        else:
            assert item['path'] in allowed, f'Cambio no autorizado: {path}'
            if item['path'] in approved:
                assert digest(path) == approved[item['path']]['sha256'], path
            changed.append(item['path'])
    report['initial_files'] = len(initial['files'])
    report['byte_identical_original_files'] = len(unchanged)
    report['controlled_changed_files'] = changed
    report['moved_notebooks'] = len(moves)

    backup = ROOT / migration['local_full_backup']['path']
    assert digest(backup) == migration['local_full_backup']['sha256']
    with ZipFile(backup) as z:
        assert z.testzip() is None
        for item in initial['files']:
            assert sha256(z.read(item['path'])).hexdigest() == item['sha256']
        for old, new in moves.items():
            before, after = json.loads(z.read(old)), load_json(ROOT / new)
            assert before['metadata'] == after['metadata']
            assert len(before['cells']) == len(after['cells'])
            for prior, current in zip(before['cells'], after['cells']):
                expected = ''.join(prior['source'])
                if prior['cell_type'] == 'markdown':
                    expected = expected.replace('](../', '](../../')
                else:
                    for old_path, new_path in moves.items():
                        expected = expected.replace(old_path, new_path)
                assert ''.join(current['source']) == expected, new
                assert {k: v for k, v in prior.items() if k != 'source'} == {
                    k: v for k, v in current.items() if k != 'source'}, new
    report['full_backup_verified'] = True
    report['notebook_outputs_and_scientific_code_preserved'] = True

    for rel in migration['manifests_updated']:
        before = load_json(TRACE / 'originales' / rel)
        current = load_json(ROOT / rel)
        current.pop('structural_refactor')
        if rel.endswith('submission_manifest.json'):
            before['project_readme']['sha256'] = digest(ROOT / 'README.md')
        else:
            before['notebook'] = moves[before['notebook']]
            if 'reference_experiment' in before:
                before['reference_experiment_sha256'] = digest(ROOT / before['reference_experiment'])
        assert before == current, f'Se alteraron campos no estructurales: {rel}'
    report['manifest_changes_limited_to_paths_and_hashes'] = True

    # Fuentes y artefactos vigentes. Los snapshots históricos no se reinterpretan.
    sub = ROOT / '99_Submissions/SUB_001'
    manifest = load_json(sub / 'submission_manifest.json')
    for key, item in manifest['sources'].items():
        assert digest(ROOT / item['path']) == item['sha256'], key
    for rel, item in manifest['artifacts'].items():
        assert digest(ROOT / rel) == item['sha256'], rel
    assert digest(ROOT / manifest['project_readme']['path']) == manifest['project_readme']['sha256']
    metadata = load_json(ROOT / '00_data/split_80_20/split_metadata.json')
    for name, expected in metadata['sources_sha256'].items():
        assert digest(ROOT / '00_data/raw' / name) == expected
    for name, expected in metadata['outputs_sha256'].items():
        assert digest(ROOT / '00_data/split_80_20' / name) == expected
    diagnostic_dir = ROOT / '05_Evaluacion_errores_SUB_001'
    diagnostic_manifest = load_json(diagnostic_dir / '00_resultados/diagnostico_manifest.json')
    for name, expected in diagnostic_manifest['files_sha256'].items():
        assert digest(diagnostic_dir / '00_resultados' / name) == expected
    assert digest(ROOT / diagnostic_manifest['module_path']) == diagnostic_manifest['module_sha256']
    assert digest(ROOT / diagnostic_manifest['notebook_path']) == diagnostic_manifest['notebook_sha256']
    report['data_holdout_models_submission_and_metric_tables_unchanged'] = True
    report['current_manifest_hashes_valid'] = True

    # Reconstituir solamente los índices de CV. No se ajusta ningún modelo.
    train = pd.read_csv(ROOT / manifest['sources']['train_local']['path'])
    assert len(train) == 117043 and train['ID'].is_unique
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=int)
    for fold, (_, valid) in enumerate(cv.split(train, train['RECARGA']), start=1):
        assert (folds[valid] == 0).all()
        folds[valid] = fold
    assert (folds > 0).all()
    diagnostic = pd.read_csv(diagnostic_dir / '00_resultados/oof_predicciones_diagnostico.csv')
    for column in ['ID', 'RECARGA', 'EDAD', 'ANTIG']:
        assert diagnostic[column].equals(train[column]), column
    assert np.array_equal(diagnostic['fold'], folds)
    assert diagnostic['probabilidad'].between(0, 1).all()
    run_checks = []
    for folder in sorted((ROOT / '06_Modelos_avanzados/00_resultados').iterdir()):
        if not folder.is_dir():
            continue
        m = load_json(folder / 'experiment_manifest.json')
        assert (ROOT / m['notebook']).is_file()
        assert digest(ROOT / m['source_train']) == m['source_train_sha256']
        assert m['cv'] == {'type': 'StratifiedKFold', 'n_splits': 5, 'shuffle': True, 'random_state': 42}
        for name, expected in m['artifact_hashes'].items():
            assert digest(folder / name) == expected, name
        if 'reference_experiment' in m:
            assert digest(ROOT / m['reference_experiment']) == m['reference_experiment_sha256']
        oof = pd.read_csv(folder / 'predicciones_oof.csv')
        for column in ['ID', 'RECARGA', 'EDAD', 'ANTIG']:
            assert oof[column].equals(train[column]), column
        assert np.array_equal(oof['fold'], folds)
        metrics = pd.read_csv(folder / 'metricas_por_fold.csv')
        assert not metrics.duplicated(['modelo', 'fold']).any()
        dtype_checks = []
        for row in metrics.itertuples(index=False):
            selected = folds == row.fold
            p = oof.loc[selected, row.modelo]
            y = train.loc[selected, 'RECARGA']
            assert p.between(0, 1).all()
            assert np.isclose(roc_auc_score(y, p), row.auc_validacion, atol=1e-12, rtol=0)
            loss64 = log_loss(y, p, labels=[0, 1])
            if not np.isclose(loss64, row.log_loss, atol=1e-12, rtol=0):
                candidates = {**m.get('candidates', {}), **m.get('new_candidates', {}),
                              **m.get('reference_candidates', {})}
                assert candidates[row.modelo]['estimator'] == 'XGBClassifier'
                # predict_proba de XGBoost devuelve float32; el array OOF era float64.
                loss32 = log_loss(y, p.to_numpy(dtype=np.float32), labels=[0, 1])
                assert np.isclose(loss32, row.log_loss, atol=1e-12, rtol=0)
                dtype_checks.append({'model': row.modelo, 'fold': int(row.fold),
                                     'original_loss_dtype': 'float32',
                                     'float64_csv_recalculation_delta': float(loss64 - row.log_loss)})
            assert np.isclose(np.mean((p - y)**2), row.brier_score, atol=1e-12, rtol=0)
        summary = pd.read_csv(folder / 'comparacion_general.csv')
        for row in summary.itertuples(index=False):
            values = metrics.loc[metrics['modelo'].eq(row.modelo), 'auc_validacion']
            assert len(values) == 5
            assert np.isclose(values.mean(), row.auc_cv_media, atol=1e-12, rtol=0)
            assert np.isclose(roc_auc_score(train['RECARGA'], oof[row.modelo]), row.auc_oof_agrupado, atol=1e-12, rtol=0)
        run_checks.append({'run_id': m['run_id'], 'rows': len(oof), 'models': int(metrics['modelo'].nunique()),
                           'fold_records_verified': len(metrics), 'original_dtype_checks': dtype_checks})
    report['original_five_fold_assignment_and_id_alignment_verified'] = True
    report['advanced_oof_checks'] = run_checks

    spec = importlib.util.spec_from_file_location('metricas_oof', diagnostic_dir / 'metricas_oof.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, actual in module.calcular_informes(diagnostic).items():
        if actual.index.name is not None:
            actual = actual.reset_index()
        saved = pd.read_csv(diagnostic_dir / '00_resultados' / f'{name}.csv')
        if 'Unnamed: 0' in saved:
            assert np.array_equal(saved['Unnamed: 0'], np.arange(len(actual)))
            saved = saved.drop(columns=['Unnamed: 0'])
        if 'fold' in actual:
            actual['fold'], saved['fold'] = actual['fold'].astype(str), saved['fold'].astype(str)
        pd.testing.assert_frame_equal(actual, saved, check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-12)
    report['diagnostic_module_import_and_four_tables_reproduced'] = True

    # Carga de modelos propios y reproducción del CSV ya emitido, sin holdout.
    schema = load_json(sub / 'feature_schema.json')
    config = load_json(sub / 'training_config.json')
    for filename, expected_rows in [('holdout_model.joblib', 117043), ('final_model.joblib', 146304)]:
        model = joblib.load(sub / filename)
        assert model.get_params() == config['effective_parameters']
        assert model.n_features_in_ == len(schema['features'])
        assert model.tree_.n_node_samples[0] == expected_rows
    final = joblib.load(sub / 'final_model.joblib')
    kaggle = pd.read_csv(ROOT / '00_data/split_80_20/val.csv')
    submission = pd.read_csv(sub / 'SUB_001.csv')
    assert kaggle['ID'].equals(submission['ID'])
    predictions = final.predict_proba(kaggle[schema['features']])[:, int(np.flatnonzero(final.classes_ == 1)[0])]
    delta = float(np.max(np.abs(predictions - submission['RECARGA'].to_numpy())))
    assert delta <= 1e-12
    report['persisted_models_loaded'] = 2
    report['existing_submission_reproduced_rows'] = len(submission)
    report['submission_max_absolute_delta'] = delta

    # Sintaxis y enlaces locales vigentes. Los snapshots tienen su contexto histórico.
    checked_links = notebooks = python_files = 0
    broken = []
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if any(part in {'.venv', '.git', '__pycache__', '.local_backups', '.ipynb_checkpoints',
                        '00_historial', 'originales'} for part in rel.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(rel))
            python_files += 1
        texts = []
        if path.suffix == '.md':
            texts = [path.read_text(encoding='utf-8')]
        if path.suffix == '.ipynb':
            nbformat.validate(nbformat.read(path, as_version=4))
            notebooks += 1
            for cell in load_json(path)['cells']:
                if cell['cell_type'] == 'code':
                    tree = ast.parse(''.join(cell['source']), filename=str(rel))
                    if rel.as_posix() in moves.values():
                        for node in tree.body:
                            if isinstance(node, ast.Assign) and any(
                                isinstance(target, ast.Name) and target.id == 'PROJECT_ROOT'
                                for target in node.targets):
                                previous_cwd = Path.cwd()
                                try:
                                    for directory in [ROOT, path.parent]:
                                        os.chdir(directory)
                                        scope = {'Path': Path}
                                        exec(compile(ast.Module(body=[node], type_ignores=[]), str(rel), 'exec'), scope)
                                        assert scope['PROJECT_ROOT'] == ROOT
                                finally:
                                    os.chdir(previous_cwd)
                elif cell['cell_type'] == 'markdown':
                    texts.append(''.join(cell['source']))
        for text in texts:
            for target in re.findall(r'\]\(([^)]+)\)', text):
                target = target.strip().strip('<>').split('#')[0]
                if not target or re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', target):
                    continue
                checked_links += 1
                if not (path.parent / unquote(target)).exists():
                    broken.append({'source': str(rel), 'target': target})
    assert not broken, broken
    report['active_notebooks_syntax_and_schema_checked'] = notebooks
    report['python_files_syntax_checked'] = python_files
    report['local_markdown_links_checked'] = checked_links
    report['moved_notebook_root_discovery_checked_from_root_and_subfolder'] = True
    # Importaciones de las bibliotecas ya instaladas, sin preflight ni ajustes GPU.
    import lightgbm, xgboost, catboost
    report['boosters_imported'] = {'lightgbm': lightgbm.__version__,
                                  'xgboost': xgboost.__version__, 'catboost': catboost.__version__}

    # Revisar la representación del índice de Git, no las salidas locales privadas.
    tracked = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
    patterns = [rb'\bgh[pousr]_[A-Za-z0-9]{25,}', rb'\bgithub_pat_[A-Za-z0-9_]{25,}',
                rb'\bsk-[A-Za-z0-9_-]{25,}', rb'\bAKIA[A-Z0-9]{16}\b',
                rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
                rb'"key"\s*:\s*"[A-Za-z0-9]{25,}"']
    for rel in filter(None, tracked):
        content = subprocess.check_output(['git', '-C', str(ROOT), 'show', ':' + rel])
        assert not any(re.search(pattern, content) for pattern in patterns), f'Posible secreto: {rel}'
        if rel.endswith('.ipynb'):
            assert all(not cell.get('outputs') and cell.get('execution_count') is None
                       for cell in json.loads(content)['cells'] if cell['cell_type'] == 'code')
        if rel.endswith('.csv'):
            assert not {'ID', 'probabilidad'}.intersection(content.splitlines()[0].decode().split(',')), rel
    for item in initial['files']:
        rel = item['path']
        if rel.endswith('.joblib') or (rel.endswith('.csv') and '/00_resultados/' not in rel) or 'predicciones' in rel:
            assert subprocess.run(['git', '-C', str(ROOT), 'check-ignore', '--quiet', rel]).returncode == 0, rel
    report['git_index_checked_files'] = len(list(filter(None, tracked)))
    report['git_notebook_outputs_and_row_level_artifacts_excluded'] = True
    report['credential_pattern_scan'] = 'No matches in reviewed patterns; not an exhaustive secret detector.'
    report['git_remote_count'] = len(subprocess.check_output(['git', '-C', str(ROOT), 'remote'], text=True).splitlines())
    report['status'] = 'passed'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--informe', type=Path, help='Guardar únicamente el informe de verificación.')
    args = parser.parse_args()
    result = verify()
    payload = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.informe:
        args.informe.write_text(payload, encoding='utf-8')
    sys.stdout.buffer.write(payload.encode('utf-8'))
