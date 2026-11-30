"""Preparación única del blending 85/15; --verify reproduce el CSV sin evaluar test.

No contiene operaciones de envío a Kaggle. Las fuentes históricas no se modifican.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / '08_Benchmark_MLP/soporte'))
from benchmark_mlp import (CONFIG, MLP, digest, epoch_fit, evaluate_tensor,
                           load_json, predict_saved, preprocess_fit, save_json,
                           seed_everything, synchronize)

OLD = ROOT / '99_Submissions/SUB_002'
MLP_RUN = ROOT / '08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466'
WEIGHT_RUN = ROOT / '08_Benchmark_MLP/00_resultados/PESOS_MLPS_20261130_144052_952531'
MANIFEST = OUT / 'submission_manifest.json'
ATOL = 1e-12


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def snapshot(folder):
    return {rel(p): digest(p) for p in sorted(folder.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def checkpoint(m):
    m['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
    m['artifacts'] = {rel(p): digest(p) for p in sorted(OUT.rglob('*'))
                      if p.is_file() and p != MANIFEST and '__pycache__' not in p.parts}
    save_json(MANIFEST, m)


def positive(model, frame, features):
    assert list(model.feature_names_in_) == features
    assert list(model.classes_) == [0, 1]
    p = model.predict_proba(frame[features])[:, 1].astype(np.float64)
    assert p.shape == (len(frame),) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()
    return p


def metrics(y, p):
    return {'auc': float(roc_auc_score(y, p)),
            'log_loss': float(log_loss(y, p, labels=[0, 1])),
            'brier': float(np.mean((np.asarray(y) - p) ** 2))}


def fit_mlp(data, features, epochs, seed, folder, device):
    start = perf_counter()
    folder.mkdir()
    pipeline, x = preprocess_fit(data[features].to_numpy(dtype=np.float64))
    seed_everything(seed)
    architecture = CONFIG['architectures']['MLP_S']
    model = MLP(len(features), **architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'],
                                 weight_decay=CONFIG['weight_decay'])
    xt = torch.as_tensor(x, device=device)
    yt = torch.as_tensor(data.RECARGA.to_numpy(), dtype=torch.float32, device=device)
    losses = []
    for epoch in range(1, epochs + 1):
        losses.append(epoch_fit(model, optimizer, xt, yt))
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(f'{folder.name}: epoca {epoch}/{epochs}, BCE online={losses[-1]:.6f}', flush=True)
    synchronize(device)
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'features': features, 'architecture': architecture, 'epoch': epochs, 'seed': seed},
               folder / 'modelo.pt')
    joblib.dump(pipeline, folder / 'preprocesador.joblib')
    # Comprobación inmediata en entrenamiento, sin consultar etiquetas del test.
    direct, _ = evaluate_tensor(model, xt[:1024])
    restored = predict_saved(folder, data.iloc[:1024], device=device)
    np.testing.assert_array_equal(direct, restored)
    return {'rows': len(data), 'epochs': epochs, 'seed': seed,
            'fit_seconds': perf_counter() - start,
            'online_loss_first': losses[0], 'online_loss_last': losses[-1],
            'all_losses_finite': bool(np.isfinite(losses).all()),
            'reload_max_difference': float(np.max(np.abs(direct - restored)))}


def verify():
    m = load_json(MANIFEST)
    for path, expected in {**m['sources'], **m['historical_preserved'], **m['artifacts']}.items():
        assert digest(ROOT / path) == expected, path
    if m['status'] != 'ready_to_submit':
        print(json.dumps({'status': m['status'], 'no_training_or_test_evaluation': True}))
        return
    plan = load_json(OUT / 'evaluation_plan.json')
    features = plan['features']
    val = pd.read_csv(ROOT / '00_data/split_80_20/val.csv', float_precision='round_trip')
    sample = pd.read_csv(ROOT / '00_data/raw/submission.csv', float_precision='round_trip')
    saved = pd.read_csv(OUT / 'SUB_003.csv', float_precision='round_trip')
    model = joblib.load(OUT / 'final_xgb.joblib')
    px = positive(model, val, features)
    pn = predict_saved(OUT / 'final_mlp', val)
    p = plan['weights']['XGBP_06'] * px + plan['weights']['MLP_S'] * pn
    assert list(saved.columns) == ['ID', 'RECARGA'] and len(saved) == len(sample) == 62702
    assert saved.ID.is_unique and saved.ID.equals(sample.ID) and saved.ID.equals(val.ID)
    np.testing.assert_allclose(saved.RECARGA, p, atol=ATOL, rtol=0)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    print(json.dumps({'status': m['status'], 'rows': len(saved),
                      'reload_max_difference': float(np.max(np.abs(saved.RECARGA - p))),
                      'test_re_evaluated': False, 'kaggle_attempt_count': 0}), flush=True)


def prepare():
    if MANIFEST.exists() or (OUT / 'evaluation_plan.json').exists():
        raise RuntimeError('SUB_003 ya iniciada; no repetir test. Usar --verify para lectura e inferencia.')
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old_manifest = load_json(OLD / 'submission_manifest.json')
    assert old_manifest['status'] == 'complete'
    for path, item in old_manifest['sources'].items():
        assert digest(ROOT / item['path']) == item['sha256'], path
    for path, item in old_manifest['artifacts'].items():
        assert digest(ROOT / path) == item['sha256'], path
    source_paths = [ROOT / '00_data/split_80_20' / name for name in ['train.csv', 'test.csv', 'val.csv', 'split_metadata.json']]
    source_paths += [ROOT / '00_data/raw/train.csv', ROOT / '00_data/raw/submission.csv',
                     OLD / 'feature_schema.json', OLD / 'metrics.json', OLD / 'test_predictions.csv',
                     OLD / 'models_test/XGBP_06.joblib', OLD / 'final_model.joblib',
                     MLP_RUN / 'configuracion.json', MLP_RUN / 'metricas_mlp_por_fold.csv',
                     WEIGHT_RUN / 'manifiesto.json', Path(__file__),
                     ROOT / '08_Benchmark_MLP/soporte/benchmark_mlp.py']
    weight_manifest = load_json(WEIGHT_RUN / 'manifiesto.json')
    assert weight_manifest['selection']['recommended_weight_percent'] == 15
    for path, expected in weight_manifest['sources'].items():
        assert digest(ROOT / path) == expected, path
    assert load_json(MLP_RUN / 'configuracion.json') == CONFIG
    folds = pd.read_csv(MLP_RUN / 'metricas_mlp_por_fold.csv')
    selected = folds.loc[folds.modelo.eq('MLP_S')].sort_values('fold')
    assert selected.fold.tolist() == [1, 2, 3, 4, 5]
    epochs = int(np.median(selected.epocas_seleccionadas))
    assert epochs == 91
    features = load_json(OLD / 'feature_schema.json')['features']
    assert len(features) == 14 and not {'ID', 'RECARGA'} & set(features)
    plan = {'submission_id': 'SUB_003', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'weights': {'XGBP_06': 0.85, 'MLP_S': 0.15}, 'features': features,
            'mlp_configuration': CONFIG, 'mlp_epochs_by_historical_fold': selected.epocas_seleccionadas.tolist(),
            'mlp_fixed_epochs': epochs, 'epoch_rule': 'median historical selected epochs; no test early stopping',
            'local_mlp_seed': 20042, 'final_mlp_seed': 20042, 'device': str(device),
            'similar_auc_tolerance': 0.0001,
            'acceptance_rule': 'ensemble test AUC >= SUB_002 XGBP_06 test AUC - 0.0001',
            'test_used_for_selection': True, 'independent_final_evaluation': False,
            'kaggle_submission_authorized': False,
            'versions': {name: version(name) for name in ['torch', 'xgboost', 'numpy', 'pandas', 'scikit-learn']}}
    save_json(OUT / 'evaluation_plan.json', plan)  # Fijado antes de entrenar y abrir test.
    m = {'submission_id': 'SUB_003', 'status': 'plan_fixed',
         'created_at_utc': plan['created_at_utc'], 'competition': 'desafio-de-programacion-2026-2',
         'sources': {rel(p): digest(p) for p in source_paths},
         'historical_preserved': {**snapshot(ROOT / '99_Submissions/SUB_001'), **snapshot(OLD)},
         'test_evaluation_count': 0, 'kaggle': {'attempt_count': 0, 'status': 'not_submitted'}}
    checkpoint(m)
    meta = load_json(ROOT / '00_data/split_80_20/split_metadata.json')
    assert meta['roles'] == {'train.csv': 'training', 'test.csv': 'local_evaluation', 'val.csv': 'unlabeled_kaggle_test'}
    for name in ['train.csv', 'test.csv', 'val.csv']:
        assert digest(ROOT / '00_data/split_80_20' / name) == meta['outputs_sha256'][name]
    train = pd.read_csv(ROOT / '00_data/split_80_20/train.csv', float_precision='round_trip')
    assert len(train) == 117043 and train.ID.is_unique
    assert list(train.drop(columns=['ID', 'RECARGA']).columns) == features
    assert not np.isinf(train[features].to_numpy()).any()
    m['local_mlp_training'] = fit_mlp(train, features, epochs, plan['local_mlp_seed'], OUT / 'local_mlp', device)
    m['status'] = 'local_mlp_trained'
    checkpoint(m)
    # Primera consulta a test en esta preparación; configuración y épocas ya fijadas.
    test = pd.read_csv(ROOT / '00_data/split_80_20/test.csv', float_precision='round_trip')
    prior = pd.read_csv(OLD / 'test_predictions.csv', float_precision='round_trip')
    assert len(test) == 29261 and test.ID.is_unique and not set(train.ID) & set(test.ID)
    assert prior.ID.equals(test.ID) and prior.RECARGA.equals(test.RECARGA)
    assert list(test.drop(columns=['ID', 'RECARGA']).columns) == features
    base = joblib.load(OLD / 'models_test/XGBP_06.joblib')
    px = positive(base, test, features)
    np.testing.assert_array_equal(px, prior.XGBP_06.to_numpy())
    pn = predict_saved(OUT / 'local_mlp', test, device=device)
    pe = 0.85 * px + 0.15 * pn
    result = {'SUB_002_XGBP_06': metrics(test.RECARGA, px), 'MLP_S': metrics(test.RECARGA, pn),
              'SUB_003_85_15': metrics(test.RECARGA, pe)}
    old_auc = load_json(OLD / 'metrics.json')['test_results'][0]['test_auc']
    assert abs(result['SUB_002_XGBP_06']['auc'] - old_auc) < ATOL
    delta = result['SUB_003_85_15']['auc'] - old_auc
    accepted = delta >= -plan['similar_auc_tolerance']
    report = {'test_rows': len(test), 'positive_count': int(test.RECARGA.sum()),
              'negative_count': int((test.RECARGA == 0).sum()), 'results': result,
              'delta_auc_vs_SUB_002': delta, 'accepted_for_SUB_003': accepted,
              'independent_final_evaluation': False, 'test_evaluation_count': 1}
    save_json(OUT / 'metrics.json', report)
    pd.DataFrame({'ID': test.ID, 'RECARGA': test.RECARGA, 'XGBP_06': px, 'MLP_S': pn,
                  'ENSEMBLE_85_15': pe}).to_csv(OUT / 'test_predictions.csv', index=False, float_format='%.17g')
    m.update(status='test_evaluated', test_evaluation_count=1, accepted=accepted)
    checkpoint(m)
    print(json.dumps(report), flush=True)
    if not accepted:
        m['status'] = 'rejected_on_test'
        checkpoint(m)
        return
    original = pd.read_csv(ROOT / '00_data/raw/train.csv', float_precision='round_trip')
    assert len(original) == 146304 and original.ID.is_unique
    pd.testing.assert_frame_equal(pd.concat([train, test]).set_index('ID').sort_index(),
                                  original.set_index('ID').sort_index())
    m['final_mlp_training'] = fit_mlp(original, features, epochs, plan['final_mlp_seed'], OUT / 'final_mlp', device)
    # El XGBoost final de SUB_002 ya está entrenado en estas mismas 146304 filas.
    shutil.copy2(OLD / 'final_model.joblib', OUT / 'final_xgb.joblib')
    assert digest(OUT / 'final_xgb.joblib') == digest(OLD / 'final_model.joblib')
    val = pd.read_csv(ROOT / '00_data/split_80_20/val.csv', float_precision='round_trip')
    sample = pd.read_csv(ROOT / '00_data/raw/submission.csv', float_precision='round_trip')
    assert len(val) == len(sample) == 62702 and val.ID.is_unique and val.ID.equals(sample.ID)
    assert list(sample.columns) == ['ID', 'RECARGA'] and 'RECARGA' not in val
    final_base = joblib.load(OUT / 'final_xgb.joblib')
    px = positive(final_base, val, features)
    pn = predict_saved(OUT / 'final_mlp', val, device=device)
    p = 0.85 * px + 0.15 * pn
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all() and np.unique(p).size > 2
    pd.DataFrame({'ID': val.ID, 'RECARGA': p}).to_csv(OUT / 'SUB_003.csv', index=False, float_format='%.17g')
    saved = pd.read_csv(OUT / 'SUB_003.csv', float_precision='round_trip')
    np.testing.assert_allclose(saved.RECARGA, p, rtol=0, atol=ATOL)
    m.update(status='ready_to_submit', submission_csv=rel(OUT / 'SUB_003.csv'), submission_rows=len(saved),
             csv_max_roundtrip_difference=float(np.max(np.abs(saved.RECARGA - p))))
    checkpoint(m)
    verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    verify() if args.verify else prepare()
