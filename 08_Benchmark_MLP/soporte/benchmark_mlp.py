"""Benchmark MLP acotado. Solo desarrollo; OOF externas congeladas y selección interna."""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / '08_Benchmark_MLP'
CONFIG = {
    'architectures': {'MLP_S': {'hidden': [64, 32], 'dropout': 0.10},
                      'MLP_M': {'hidden': [128, 64, 32], 'dropout': 0.15},
                      'MLP_L': {'hidden': [256, 128, 64], 'dropout': 0.20}},
    'optimizer': 'AdamW', 'learning_rate': 0.001, 'weight_decay': 0.0001,
    'batch_size': 512, 'max_epochs': 150, 'patience': 15,
    'early_stopping_metric': 'inner_validation_BCE_loss_minimum', 'min_delta': 0.0,
    'inner_validation_fraction': 0.20, 'inner_seed_base': 4200,
    'selection_seed_base': 10000, 'refit_seed_base': 20000,
    'seed_rule': 'base + fold; mismas semillas por fold entre arquitecturas',
    'outer_cv': {'type': 'StratifiedKFold', 'n_splits': 5, 'shuffle': True, 'random_state': 42},
    'preprocessing': 'median imputation keep_empty_features + StandardScaler, fold-local',
    'selection_refit': 'fresh model; full external training; selected epoch count',
    'class_weight': None, 'oversampling': False, 'precision': 'float32; no AMP; no TF32',
    'deterministic_algorithms': True, 'inference_batch_size': 8192,
    'segments': {'Nuevos': 'ANTIG <= 3', 'Medios': '3 < ANTIG <= 12',
                 'Antiguos': 'ANTIG > 12', 'EDAD=80': 'EDAD == 80', 'Otras edades': 'EDAD != 80'},
}
TREE_RUNS = {
    'XGBP_06': '07_Optimizacion_de_modelos/00_resultados/TUNE_XGBP_20261124_233009_832989',
    'CAT_07': '07_Optimizacion_de_modelos/00_resultados/TUNE_CAT_20261124_234135_611252',
    'LGB_06': '07_Optimizacion_de_modelos/00_resultados/TUNE_LGB_20261124_234417_886315',
    'RandomForest_300': '06_Modelos_avanzados/00_resultados/RUN_20261124_191946_164533',
}


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def document_run(out, details):
    """Conserva el contexto de nuevas ejecuciones en el README de la fase."""
    text = '\n\n### Ejecución ' + Path(out).name + '\n\n```json\n'
    text += json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False) + '\n```\n'
    with (PHASE / 'README.md').open('a', encoding='utf-8') as stream:
        stream.write(text)


def read_sources():
    """No abre test.csv, val.csv, train original ni modelos de submissions."""
    tracked = {}
    def checked(path, expected=None):
        path = Path(path)
        actual = digest(path)
        if expected is not None:
            assert actual == expected, f'Hash cambiado: {path}'
        tracked[relative(path)] = actual
        return path

    metadata = load_json(checked(ROOT / '00_data/split_80_20/split_metadata.json'))
    assert metadata['roles'] == {'train.csv': 'training', 'test.csv': 'local_evaluation',
                                 'val.csv': 'unlabeled_kaggle_test'}
    schema = load_json(checked(ROOT / '99_Submissions/SUB_001/feature_schema.json'))
    features = schema['features']
    assert len(features) == 14 and len(set(features)) == 14
    assert not {'ID', 'RECARGA'} & set(features)
    train_path = checked(ROOT / '00_data/split_80_20/train.csv', metadata['outputs_sha256']['train.csv'])
    data = pd.read_csv(train_path, float_precision='round_trip')
    assert len(data) == 117043 and data.ID.is_unique and data.ID.notna().all()
    assert set(data.RECARGA.unique()) == {0, 1} and data.RECARGA.notna().all()
    assert list(data.drop(columns=['ID', 'RECARGA']).columns) == features
    x = data[features].to_numpy(dtype=np.float64)
    assert not np.isinf(x).any(), 'Inf requiere investigar; no se sustituye silenciosamente.'
    assert data[['EDAD', 'ANTIG']].notna().all().all(), 'Segmentos originales requieren valores conocidos.'

    folder = ROOT / '05_Evaluacion_errores_SUB_001/00_resultados'
    provenance = load_json(checked(folder / 'oof_procedencia.json'))
    assert provenance['cv'] == CONFIG['outer_cv']
    assert provenance['new_max_months'] == 3 and provenance['mid_max_months'] == 12
    assert provenance['train_sha256'] == digest(train_path)
    original = pd.read_csv(checked(folder / 'oof_predicciones_diagnostico.csv', provenance['predictions_sha256']),
                           float_precision='round_trip')
    assert original.ID.equals(data.ID) and original.RECARGA.equals(data.RECARGA)
    assignment = original['fold'].to_numpy(dtype=int)
    assert set(assignment) == {1, 2, 3, 4, 5}
    reconstructed = np.zeros(len(data), dtype=int)
    for fold, (_, ix) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(x, data.RECARGA), 1):
        reconstructed[ix] = fold
    np.testing.assert_array_equal(assignment, reconstructed)
    # La asignación usada procede del archivo histórico, no de una nueva división.
    folds = [(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(1, 6)]
    inner = {}
    for fold, (fit, valid) in enumerate(folds, 1):
        a, b = train_test_split(fit, test_size=CONFIG['inner_validation_fraction'],
                               random_state=CONFIG['inner_seed_base'] + fold,
                               stratify=data.RECARGA.iloc[fit])
        assert not set(a) & set(b) and not set(fit) & set(valid)
        assert set(a) | set(b) == set(fit)
        assert all(data.RECARGA.iloc[ix].nunique() == 2 for ix in [a, b, fit, valid])
        inner[fold] = (a, b)

    tree_oof, metric_tables, tree_metadata = {}, [], {}
    for name, directory in TREE_RUNS.items():
        folder = ROOT / directory
        m = load_json(checked(folder / 'experiment_manifest.json'))
        assert m['source_train_sha256'] == digest(train_path) and m['features'] == features
        assert m['cv'] == CONFIG['outer_cv'] and not m['holdout_used']
        if name != 'RandomForest_300':
            sel = load_json(checked(folder / 'seleccion.json', m['artifact_hashes']['seleccion.json']))
            assert sel['selected_configuration'] == name
            table = pd.read_csv(checked(folder / 'comparacion_general.csv', m['artifact_hashes']['comparacion_general.csv']))
            assert table.sort_values(['auc_cv_media', 'log_loss_media', 'segundos_ajuste_total'],
                                     ascending=[False, True, True], kind='stable').iloc[0].modelo == name
            parameters = sel['selected_parameters']
        else:
            parameters = m['candidates'][name]
        source = pd.read_csv(checked(folder / 'predicciones_oof.csv', m['artifact_hashes']['predicciones_oof.csv']),
                             usecols=['ID', 'RECARGA', 'EDAD', 'ANTIG', 'fold', name], float_precision='round_trip')
        for col in ['ID', 'RECARGA', 'EDAD', 'ANTIG']:
            np.testing.assert_array_equal(source[col].to_numpy(), data[col].to_numpy())
        np.testing.assert_array_equal(source['fold'], assignment)
        p = source[name].to_numpy(dtype=np.float64)
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        table = pd.read_csv(checked(folder / 'metricas_por_fold.csv', m['artifact_hashes']['metricas_por_fold.csv']))
        table = table.loc[table.modelo.eq(name)].copy()
        assert len(table) == 5 and set(table.fold) == {1, 2, 3, 4, 5}
        for row in table.itertuples():
            v = assignment == row.fold
            assert np.isclose(roc_auc_score(data.RECARGA[v], p[v]), row.auc_validacion, atol=1e-12, rtol=0)
            # Se recalculan pérdidas en float64 para todas las familias, sin ajustar modelos.
            table.loc[table.fold.eq(row.fold), 'log_loss'] = log_loss(data.RECARGA[v], p[v], labels=[0, 1])
            table.loc[table.fold.eq(row.fold), 'brier_score'] = np.mean((data.RECARGA[v] - p[v]) ** 2)
        table['origen'] = 'historico_congelado'
        metric_tables.append(table)
        tree_oof[name] = p
        tree_metadata[name] = {'source_run': directory, 'parameters': parameters,
                               'versions': m['versions'], 'selected_on_reused_outer_cv': name != 'RandomForest_300'}
    return data, features, assignment, folds, inner, tree_oof, pd.concat(metric_tables, ignore_index=True), tracked, tree_metadata


class MLP(nn.Module):
    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        layers = []
        current = n_features
        for i, width in enumerate(hidden):
            layers.extend([nn.Linear(current, width), nn.ReLU()])
            if i < len(hidden) - 1:
                layers.append(nn.Dropout(dropout))
            current = width
        layers.append(nn.Linear(current, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def preprocess_fit(x):
    pipeline = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler())
    transformed = pipeline.fit_transform(x).astype(np.float32)
    assert transformed.shape == x.shape and np.isfinite(transformed).all()
    return pipeline, transformed


def transform(pipeline, x):
    values = pipeline.transform(x).astype(np.float32)
    assert np.isfinite(values).all() and values.shape == x.shape
    return values


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


@torch.no_grad()
def evaluate_tensor(model, x, y=None):
    model.eval()
    logits = torch.cat([model(x[i:i + CONFIG['inference_batch_size']])
                        for i in range(0, len(x), CONFIG['inference_batch_size'])])
    assert torch.isfinite(logits).all().item(), 'Logits no finitos'
    loss = float(nn.functional.binary_cross_entropy_with_logits(logits, y).item()) if y is not None else None
    p = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    return p, loss


def epoch_fit(model, optimizer, x, y):
    model.train()
    order = torch.randperm(len(x), device=x.device)
    accumulated = torch.zeros((), device=x.device)
    for start in range(0, len(x), CONFIG['batch_size']):
        ix = order[start:start + CONFIG['batch_size']]
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[ix]), y[ix])
        loss.backward()
        optimizer.step()
        accumulated += loss.detach() * len(ix)
    value = float((accumulated / len(x)).item())
    if not np.isfinite(value):
        raise FloatingPointError('Pérdida no finita; se aborta antes de generar métricas.')
    return value


def fit_selection(name, architecture, fold, x, y, internal, out, device):
    start = perf_counter()
    fit, val = internal
    preprocessor, a = preprocess_fit(x[fit])
    b = transform(preprocessor, x[val])
    seed = CONFIG['selection_seed_base'] + fold
    seed_everything(seed)
    model = MLP(x.shape[1], **architecture).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    xa, xb = torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)
    ya = torch.as_tensor(y[fit], dtype=torch.float32, device=device)
    yb = torch.as_tensor(y[val], dtype=torch.float32, device=device)
    history, best, best_epoch, stale, state = [], float('inf'), 0, 0, None
    for epoch in range(1, CONFIG['max_epochs'] + 1):
        online = epoch_fit(model, opt, xa, ya)
        _, train_loss = evaluate_tensor(model, xa, ya)
        pv, validation_loss = evaluate_tensor(model, xb, yb)
        assert np.isfinite(validation_loss)
        history.append({'modelo': name, 'fold': fold, 'etapa': 'seleccion_interna', 'epoca': epoch,
                         'loss_online_dropout': online, 'loss_ajuste_eval': train_loss,
                         'loss_validacion_interna': validation_loss,
                         'auc_validacion_interna': float(roc_auc_score(y[val], pv))})
        if validation_loss < best - CONFIG['min_delta']:
            best, best_epoch, stale = validation_loss, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= CONFIG['patience']:
            print(f'{name} fold {fold} interna época {epoch}: BCE={validation_loss:.6f}, mejor={best_epoch}', flush=True)
        if stale >= CONFIG['patience']:
            break
    folder = out / 'modelos' / name / f'fold_{fold}'
    folder.mkdir(parents=True)
    torch.save({'state_dict': state, 'features_count': x.shape[1], 'architecture': architecture,
                'epoch': best_epoch, 'seed': seed}, folder / 'seleccion_interna.pt')
    joblib.dump(preprocessor, folder / 'preprocesador_interno.joblib')
    pd.DataFrame(history).to_csv(folder / 'historial_interno.csv', index=False)
    synchronize(device)
    return best_epoch, len(history), best, perf_counter() - start, history


def fit_refit(name, architecture, fold, selected_epochs, x, y, fit, valid, out, features, device):
    start = perf_counter()
    preprocessor, a = preprocess_fit(x[fit])
    seed = CONFIG['refit_seed_base'] + fold
    seed_everything(seed)
    model = MLP(x.shape[1], **architecture).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
    xa = torch.as_tensor(a, device=device)
    ya = torch.as_tensor(y[fit], dtype=torch.float32, device=device)
    history = []
    for epoch in range(1, selected_epochs + 1):
        online = epoch_fit(model, opt, xa, ya)
        history.append({'modelo': name, 'fold': fold, 'etapa': 'reajuste_externo', 'epoca': epoch,
                         'loss_online_dropout': online})
        if epoch % 25 == 0:
            print(f'{name} fold {fold} reajuste época {epoch}/{selected_epochs}', flush=True)
    synchronize(device)
    seconds = perf_counter() - start
    # Primera consulta a características y etiquetas de la validación externa para este modelo.
    start_prediction = perf_counter()
    pf, fit_loss = evaluate_tensor(model, xa, ya)
    xv = torch.as_tensor(transform(preprocessor, x[valid]), device=device)
    pv, _ = evaluate_tensor(model, xv)
    synchronize(device)
    prediction_seconds = perf_counter() - start_prediction
    folder = out / 'modelos' / name / f'fold_{fold}'
    torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'features': features, 'architecture': architecture, 'epoch': selected_epochs,
                'seed': seed, 'fold': fold}, folder / 'modelo.pt')
    joblib.dump(preprocessor, folder / 'preprocesador.joblib')
    pd.DataFrame(history).to_csv(folder / 'historial_reajuste.csv', index=False)
    # Recargar ambos artefactos y reproducir todo el fold OOF, sin entrenar otra vez.
    reloaded = predict_saved(folder, pd.DataFrame(x[valid], columns=features), device=device)
    maximum = float(np.max(np.abs(reloaded - pv)))
    np.testing.assert_allclose(reloaded, pv, rtol=0, atol=1e-7)
    return pv, {'auc_ajuste': float(roc_auc_score(y[fit], pf)), 'loss_ajuste_eval': fit_loss,
                'segundos_reajuste': seconds, 'segundos_prediccion': prediction_seconds,
                'recarga_modelo_max_diferencia': maximum}, history


def predict_saved(folder, frame, device=None):
    """Inferencia de UN fold persistido; no promedia ni ajusta modelos."""
    folder = Path(folder)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    record = torch.load(folder / 'modelo.pt', map_location='cpu', weights_only=True)
    assert set(record['features']).issubset(frame.columns)
    x = frame[record['features']].to_numpy(dtype=np.float64)
    pipeline = joblib.load(folder / 'preprocesador.joblib')
    model = MLP(len(record['features']), **record['architecture']).to(device)
    model.load_state_dict(record['state_dict'])
    p, _ = evaluate_tensor(model, torch.as_tensor(transform(pipeline, x), device=device))
    return p


def run_experiment():
    started = perf_counter()
    data, features, assignment, folds, inner, tree_oof, tree_metrics, sources, tree_metadata = read_sources()
    run_id = datetime.now(timezone.utc).strftime('MLP_%Y%m%d_%H%M%S_%f')
    out = PHASE / '00_resultados' / run_id
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    seed_everything(42)
    env = {'python': platform.python_version(), 'platform': platform.platform(),
           'versions': {p: version(p) for p in ['torch', 'numpy', 'pandas', 'scikit-learn', 'joblib', 'matplotlib']},
           'device': str(device), 'cuda_runtime': torch.version.cuda,
           'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
           'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
           'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
           'threads': torch.get_num_threads()}
    save_json(out / 'configuracion.json', CONFIG)
    # Guardar índices internos exactos por fold sin extraer nada de archivos reservados.
    np.savez_compressed(out / 'indices_internos.npz', **{f'fold_{f}_{role}': ix for f, pair in inner.items()
                                                      for role, ix in zip(['fit', 'validation'], pair)})
    assignments = data[['ID', 'RECARGA']].copy()
    assignments.insert(0, 'row_index', np.arange(len(data)))
    assignments['fold'] = assignment
    assignments.to_csv(out / 'asignacion_folds.csv', index=False)
    x, y = data[features].to_numpy(dtype=np.float64), data.RECARGA.to_numpy(dtype=int)
    inspection = data[features].describe(percentiles=[.01, .5, .95, .99, .999]).T
    inspection['faltantes'] = data[features].isna().sum()
    inspection['ceros'] = data[features].eq(0).sum()
    inspection.to_csv(out / 'metricas_inspeccion_entrada.csv')
    oof_frame = data[['ID', 'RECARGA', 'EDAD', 'ANTIG']].copy()
    oof_frame.insert(0, 'row_index', np.arange(len(data)))
    oof_frame['fold'] = assignment
    for name, p in tree_oof.items():
        oof_frame[name] = p
    fold_records, histories = [], []
    for name, architecture in CONFIG['architectures'].items():
        p = np.full(len(data), np.nan)
        for fold, (fit, valid) in enumerate(folds, 1):
            fold_start = perf_counter()
            print(f'INICIO {name} fold {fold} | {device}', flush=True)
            epochs, ran, best_loss, selection_seconds, history = fit_selection(name, architecture, fold, x, y, inner[fold], out, device)
            histories.extend(history)
            pv, fitted, history = fit_refit(name, architecture, fold, epochs, x, y, fit, valid, out, features, device)
            histories.extend(history)
            assert np.isnan(p[valid]).all()
            p[valid] = pv
            auc = float(roc_auc_score(y[valid], pv))
            record = {'modelo': name, 'fold': fold, 'origen': 'MLP_nuevo',
                      'n_ajuste': len(fit), 'n_validacion': len(valid),
                      'n_ajuste_interno': len(inner[fold][0]), 'n_validacion_interna': len(inner[fold][1]),
                      'epocas_seleccionadas': epochs, 'epocas_ejecutadas_internas': ran,
                      'mejor_loss_interna': best_loss, 'alcanza_maximo_epocas': ran == CONFIG['max_epochs'],
                      'semilla_interna': CONFIG['inner_seed_base'] + fold,
                      'semilla_seleccion': CONFIG['selection_seed_base'] + fold,
                      'semilla_reajuste': CONFIG['refit_seed_base'] + fold,
                      'auc_validacion': auc, 'log_loss': float(log_loss(y[valid], pv, labels=[0, 1])),
                      'brier_score': float(np.mean((pv - y[valid]) ** 2)),
                      'segundos_seleccion': selection_seconds, **fitted}
            record['brecha_auc'] = record['auc_ajuste'] - auc
            record['segundos_ajuste'] = selection_seconds + fitted['segundos_reajuste']
            record['segundos_totales'] = perf_counter() - fold_start
            fold_records.append(record)
            pd.concat([tree_metrics, pd.DataFrame(fold_records)], ignore_index=True).to_csv(
                out / 'metricas_por_fold.csv', index=False)
            print(f'FIN {name} fold {fold}: AUC={auc:.6f}, épocas={epochs}, total={record["segundos_totales"]:.1f}s', flush=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        assert np.isfinite(p).all()
        oof_frame[name] = p
        exported = oof_frame[['row_index', 'ID', 'RECARGA', 'EDAD', 'ANTIG', 'fold', name]].rename(columns={name: 'probabilidad'})
        exported.to_csv(out / f'oof_{name}.csv', index=False, float_format='%.17g')
    assert len(fold_records) == 15
    pd.DataFrame(histories).to_csv(out / 'historiales_entrenamiento.csv', index=False)
    pd.concat([tree_metrics, pd.DataFrame(fold_records)], ignore_index=True).to_csv(out / 'metricas_por_fold.csv', index=False)
    oof_frame.to_csv(out / 'predicciones_oof.csv', index=False, float_format='%.17g')
    assert all(digest(ROOT / p) == h for p, h in sources.items())
    document_run(out, {
        'completed_at_utc': datetime.now(timezone.utc).isoformat(),
        'rows': len(data), 'features': features, 'target': 'RECARGA', 'id_column': 'ID',
        'sources': sources, 'tree_models': tree_metadata, 'environment': env,
        'fits': {'inner_selection': 15, 'outer_refit': 15, 'tree_fits': 0},
        'holdout_used': False, 'kaggle_test_used': False, 'submission_performed': False,
        'train_seconds_elapsed': perf_counter() - started,
    })
    print('RESULTADOS:', out, flush=True)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ejecutar', action='store_true', help='Autoriza exactamente las 3 arquitecturas × 5 folds; crea otra ejecución.')
    args = parser.parse_args()
    if args.ejecutar:
        run_experiment()
    else:
        parser.error('Se requiere --ejecutar para entrenar. No se entrena de manera implícita.')
