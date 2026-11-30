"""Diagnóstico descriptivo consumido por el notebook. No ajusta predictores."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from feature_engineering import (ORIGINALS, FAMILIES, TRAFFIC, LOG_SOURCES, PEAK, PEAK_ATOL,
                                 FeatureConfig, catalogue, configurations, feature_names, transform_features)
from controles_features import run_checks

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / '10_Feature_engineering'
MLP_RUN = ROOT / '08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466'
WEIGHT_RUN = ROOT / '08_Benchmark_MLP/00_resultados/PESOS_MLPS_20261130_144052_952531'
FINALISTS = ROOT / '07_Optimizacion_de_modelos/00_resultados/FINALISTAS_20261124_235735_400995'


def digest(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_context():
    sources = {}

    def checked(path, expected=None):
        path = Path(path)
        actual = digest(path)
        if expected is not None:
            assert actual == expected, path
        sources[path.relative_to(ROOT).as_posix()] = actual
        return path

    def read_json(path):
        return json.loads(checked(path).read_text(encoding='utf-8'))

    meta = read_json(ROOT / '00_data/split_80_20/split_metadata.json')
    assert meta['roles'] == {'train.csv': 'training', 'test.csv': 'local_evaluation', 'val.csv': 'unlabeled_kaggle_test'}
    train_path = checked(ROOT / '00_data/split_80_20/train.csv', meta['outputs_sha256']['train.csv'])
    data = pd.read_csv(train_path, float_precision='round_trip')
    assert len(data) == 117043 and data.ID.is_unique and data.ID.notna().all()
    assert list(data.drop(columns=['ID', 'RECARGA']).columns) == list(ORIGINALS)
    assert set(data.RECARGA.unique()) == {0, 1} and not data.RECARGA.isna().any()
    provenance = read_json(ROOT / '05_Evaluacion_errores_SUB_001/00_resultados/oof_procedencia.json')
    assert (provenance['new_max_months'], provenance['mid_max_months']) == (3, 12)
    assert provenance['train_sha256'] == digest(train_path)
    # Recuperación, no reconstrucción ni nueva división de los folds.
    assignment_path = checked(ROOT / '05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv',
                              provenance['predictions_sha256'])
    assignment = pd.read_csv(assignment_path, usecols=['ID', 'RECARGA', 'fold'])
    assert assignment.ID.equals(data.ID) and assignment.RECARGA.equals(data.RECARGA)
    assert set(assignment.fold) == {1, 2, 3, 4, 5}
    final_manifest = read_json(FINALISTS / 'comparison_manifest.json')
    assert final_manifest['features'] == list(ORIGINALS)
    final_table = pd.read_csv(checked(FINALISTS / 'comparacion_general.csv',
                                     final_manifest['artifact_hashes']['comparacion_general.csv']))
    weight_manifest = read_json(WEIGHT_RUN / 'manifiesto.json')
    assert weight_manifest['selection']['recommended_weight_percent'] == 15
    mlp_path = MLP_RUN / 'comparacion_general.csv'
    mlp = pd.read_csv(checked(mlp_path, weight_manifest['sources'][mlp_path.relative_to(ROOT).as_posix()]))
    weight_table = pd.read_csv(checked(WEIGHT_RUN / 'comparacion_general.csv',
                                     weight_manifest['artifact_hashes']['comparacion_general.csv']))
    records = []
    mapping = {'XGBP_06': ('XGBoost_paralelo_ajustado', 0.9187227412638761),
               'CAT_07': ('CatBoost_ajustado', 0.9185594855096271),
               'LGB_06': ('LightGBM_ajustado', 0.9183614435095346)}
    for model, (name, expected) in mapping.items():
        a = float(mlp.loc[mlp.modelo.eq(model), 'auc_cv_media'].iloc[0])
        b = float(final_table.loc[final_table.modelo.eq(name), 'auc_cv_media'].iloc[0])
        assert np.isclose(a, b, atol=1e-14, rtol=0) and np.isclose(a, expected, atol=1e-14, rtol=0)
        records.append({'modelo': model, 'auc_cv_media': a, 'origen': 'fases 07 y 08; coincidencia verificada'})
    a = float(mlp.loc[mlp.modelo.eq('MLP_S'), 'auc_cv_media'].iloc[0])
    assert np.isclose(a, 0.9133151170640634, atol=1e-14, rtol=0)
    records.append({'modelo': 'MLP_S', 'auc_cv_media': a, 'origen': 'fase 08, benchmark congelado'})
    a = float(weight_table.loc[weight_table.weight_percent.eq(15), 'auc_cv_media'].iloc[0])
    assert np.isclose(a, 0.9189879136863282, atol=1e-14, rtol=0)
    records.append({'modelo': 'HORIZONTAL_85_15', 'auc_cv_media': a, 'origen': 'fase 08, ponderaciones congeladas'})
    documents = ['00_data/raw/diccionario_columnas.md', '01_EDA_primera_iteracion/02_conclusiones.md',
                 '03_EDA_segunda_iteracion/02_conclusiones.md',
                 '05_Evaluacion_errores_SUB_001/01_diagnostico_roc_SUB_001.ipynb',
                 '05_Evaluacion_errores_SUB_001/00_resultados/metricas_segmentos.csv',
                 '05_Evaluacion_errores_SUB_001/00_resultados/descomposicion_auc.csv',
                 '07_Optimizacion_de_modelos/README.md', '08_Benchmark_MLP/02_conclusiones.md',
                 '09_Boosting_neuronal/02_conclusiones.md']
    for path in documents:
        checked(ROOT / path)
    return data, assignment, pd.DataFrame(records), sources


def populations(data):
    age, tenure = data.EDAD.eq(80), data.ANTIG
    groups = {'Global': np.ones(len(data), dtype=bool), 'Nuevos': tenure.le(3),
              'Medios': tenure.gt(3) & tenure.le(12), 'Antiguos': tenure.gt(12),
              'EDAD=80': age, 'Otras edades': ~age}
    for a, mask in [('EDAD=80', age), ('Otras edades', ~age)]:
        for t in ['Nuevos', 'Medios', 'Antiguos']:
            groups[f'{a} | {t}'] = mask & groups[t]
    return {name: np.asarray(mask, dtype=bool) for name, mask in groups.items()}


def rho(x, y):
    return float(pd.Series(np.asarray(x)).corr(pd.Series(np.asarray(y)), method='spearman')) if len(np.unique(x)) > 1 and len(np.unique(y)) > 1 else np.nan


def describe(x, y):
    values = np.asarray(x, dtype=np.float64)
    finite = values[np.isfinite(values)]
    q = np.quantile(finite, [0, .01, .25, .5, .75, .95, .99, 1])
    return {'n': len(values), 'positivos': int(np.sum(y)), 'negativos': int(len(y)-np.sum(y)),
            'prevalencia': float(np.mean(y)), 'dtype': str(x.dtype), 'n_unicos': int(x.nunique(dropna=True)),
            'valores_unicos_si_hasta_20': json.dumps(sorted(x.unique().tolist())) if x.nunique() <= 20 else 'Continuo: consultar cuantiles y n_unicos',
            'n_ceros': int((values == 0).sum()), 'prop_ceros': float(np.mean(values == 0)),
            'n_nan': int(np.isnan(values).sum()), 'n_inf': int(np.isinf(values).sum()),
            'media': float(np.mean(finite)), 'std': float(np.std(finite, ddof=1)) if len(finite)>1 else 0.0,
            **{name: float(v) for name, v in zip(['min', 'p01', 'p25', 'p50', 'p75', 'p95', 'p99', 'max'], q)},
            'spearman_recarga': rho(values, y)}


def bins_for(x):
    values = np.asarray(x, dtype=float)
    if len(np.unique(values)) <= 10:
        return pd.Series([f'valor={v:g}' for v in values]), 'valor discreto'
    # Ceros separados; no se eliminan negativos ni colas. Bordes solo descriptivos.
    result = np.full(len(values), 'cero', dtype=object)
    for name, mask in [('negativo', values < 0), ('positivo', values > 0)]:
        if mask.any():
            codes = pd.qcut(values[mask], q=10, duplicates='drop')
            if len(codes.categories) == 0:
                result[mask] = f'{name}: constante={values[mask][0]:g}'
            else:
                result[mask] = [f'{name}: {interval}' for interval in codes]
    return pd.Series(result), 'cuantiles por signo; cero separado; bordes descriptivos, no predictivos'


def tables(data, frame):
    cat = catalogue().set_index('nombre')
    y = data.RECARGA.to_numpy(dtype=int)
    masks = populations(data)
    summaries, discrete, class_summaries, intervals = [], [], [], []
    for name in frame:
        family = cat.loc[name, 'familia']
        for group, mask in masks.items():
            xg, yg = frame[name].iloc[np.flatnonzero(mask)], y[mask]
            summaries.append({'nombre': name, 'familia': family, 'segmento': group, **describe(xg, yg)})
            if frame[name].nunique() <= 10:
                for value in sorted(frame[name].unique()):
                    active = xg.to_numpy() == value
                    n, positives = int(active.sum()), int(yg[active].sum())
                    discrete.append({'nombre': name, 'familia': family, 'segmento': group, 'valor': float(value),
                                     'n': n, 'positivos': positives, 'negativos': n-positives,
                                     'frecuencia_segmento': n/len(yg), 'tasa_recarga': positives/n if n else np.nan,
                                     'estado': 'Sin observaciones' if n == 0 else 'Descriptivo; sin causalidad'})
        for label in [0, 1]:
            class_summaries.append({'nombre': name, 'familia': family, 'RECARGA': label,
                                    **describe(frame[name].iloc[np.flatnonzero(y == label)], y[y == label])})
        bins, method = bins_for(frame[name])
        # El orden se fija por valor numérico medio; no por la tasa del objetivo.
        binned = pd.DataFrame({'bin': bins, 'x': frame[name].to_numpy(), 'y': y})
        grouped = binned.groupby('bin', sort=False).agg(n=('y', 'size'), positivos=('y', 'sum'),
                     minimo=('x', 'min'), maximo=('x', 'max'), media=('x', 'mean')).sort_values('media')
        for order, (label, row) in enumerate(grouped.iterrows()):
            intervals.append({'nombre': name, 'familia': family, 'orden': order, 'intervalo': str(label),
                              'metodo': method, 'n': int(row.n), 'positivos': int(row.positivos),
                              'negativos': int(row.n-row.positivos), 'tasa_recarga': row.positivos/row.n,
                              'minimo': row.minimo, 'maximo': row.maximo, 'media': row.media})
    return {'metricas_por_segmento': pd.DataFrame(summaries),
            'metricas_frecuencias': pd.DataFrame(discrete), 'metricas_por_clase': pd.DataFrame(class_summaries),
            'metricas_intervalos': pd.DataFrame(intervals)}


def redundancies(frame):
    corr = frame.corr(method='spearman')
    pairs, exact = [], []
    for i, a in enumerate(frame):
        for j in range(i + 1, len(frame.columns)):
            b = frame.columns[j]
            value = corr.iloc[i, j]
            if np.isfinite(value) and abs(value) >= .95:
                pairs.append({'variable_a': a, 'variable_b': b, 'spearman': float(value),
                              'lectura': 'Asociación marginal alta; no implica exclusión automática'})
            if np.array_equal(frame[a].to_numpy(), frame[b].to_numpy()):
                exact.append({'relacion': f'{a} == {b}', 'tipo': 'igualdad empírica en desarrollo', 'error_maximo': 0.0})
    for prefix in ['LLAMADAS', 'MB']:
        cols = [f'{prefix}_{s}' for s in ['INACTIVIDAD_PERSISTENTE', 'ACTIVACION', 'DESACTIVACION', 'ACTIVIDAD_PERSISTENTE']]
        exact.append({'relacion': ' + '.join(cols) + ' = 1', 'tipo': 'identidad algebraica; simplex',
                      'error_maximo': float(np.max(np.abs(frame[cols].sum(axis=1)-1)))})
    exact.append({'relacion': 'ES_NUEVO + ES_MEDIO + ES_ANTIGUO = 1', 'tipo': 'identidad algebraica; simplex',
                  'error_maximo': float(np.max(np.abs(frame[['ES_NUEVO', 'ES_MEDIO', 'ES_ANTIGUO']].sum(axis=1)-1)))})
    exact.append({'relacion': 'N_ACTIVIDADES_POSITIVAS = activacion_L + desactivacion_L + 2*persistente_L + activacion_MB + desactivacion_MB + 2*persistente_MB',
                  'tipo': 'identidad algebraica entre familias', 'error_maximo': float(np.max(np.abs(
                      frame.N_ACTIVIDADES_POSITIVAS.to_numpy(dtype=float) - sum(
                          frame[f'{p}_ACTIVACION'].to_numpy(dtype=float) + frame[f'{p}_DESACTIVACION'].to_numpy(dtype=float) +
                          2*frame[f'{p}_ACTIVIDAD_PERSISTENTE'].to_numpy(dtype=float) for p in ['LLAMADAS', 'MB']))))})
    for suffix, cur, prev in [('SEGUNDOS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
        for formula, left, right in [
            (f'DELTA_LOG_{suffix} = LOG1P_{cur} - LOG1P_{prev}', frame[f'DELTA_LOG_{suffix}'], frame[f'LOG1P_{cur}']-frame[f'LOG1P_{prev}']),
            (f'2*{cur} = TOTAL_{suffix} + DELTA_{suffix}', 2*frame[cur], frame[f'TOTAL_{suffix}']+frame[f'DELTA_{suffix}'])]:
            exact.append({'relacion': formula, 'tipo': 'identidad algebraica; error de punto flotante posible',
                          'error_maximo': float(np.max(np.abs(left-right)))})
    return pd.DataFrame(pairs), pd.DataFrame(exact), corr


def visual(value):
    x = np.asarray(value, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def plots(data, frame, reports, out):
    directory = out / 'graficos'; directory.mkdir()
    y = data.RECARGA.to_numpy()
    palette = ['#b64242', '#2466a0']
    groups = ['Nuevos', 'Medios', 'Antiguos', 'EDAD=80', 'Otras edades']
    for number, name in enumerate(frame, 1):
        x = frame[name].to_numpy(dtype=float)
        discrete = np.unique(x).size <= 10
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.2))
        if discrete:
            values, n = np.unique(x, return_counts=True)
            ax[0].bar([f'{v:g}' for v in values], n/len(x), color='#598e75')
            ax[0].set(xlabel='Valor', ylabel='Proporción de observaciones')
        else:
            z = visual(x)
            edges = np.linspace(z.min(), z.max(), 61)
            for label in [0, 1]:
                ax[0].hist(z[y == label], bins=edges, weights=np.full((y == label).sum(), 1/(y == label).sum()),
                           alpha=.55, color=palette[label], label=f'RECARGA={label}')
            ax[0].legend(fontsize=8)
            ax[0].set(xlabel='sign(x) × log1p(abs(x)); solo visualización', ylabel='Proporción dentro de cada clase')
        ax[0].set_title('Distribución completa; sin recortar colas')
        b = reports['metricas_intervalos'].query('nombre == @name').sort_values('orden')
        ax[1].plot(range(len(b)), b.tasa_recarga, 'o-', color=palette[1])
        ax[1].axhline(y.mean(), color='gray', ls='--', label='Prevalencia global')
        ax[1].set(xlabel='Grupo ordenado por valor (bordes y n en tabla)', ylabel='Tasa de recarga', ylim=(-.03, 1.03))
        ax[1].set_title('Asociación descriptiva; ceros separados')
        ax[1].legend(fontsize=8)
        s = reports['metricas_por_segmento'].query('nombre == @name').set_index('segmento').loc[groups]
        ax[2].bar(range(5), s.media if discrete else visual(s.p50), color='#598e75')
        ax[2].set_xticks(range(5), groups, rotation=25, ha='right')
        ax[2].set_ylabel('Media (prevalencia si binaria)' if discrete else 'Mediana en escala sign × log1p(abs)')
        ax[2].set_title('Comportamiento por población')
        fig.suptitle(name, fontsize=12)
        fig.tight_layout()
        fig.savefig(directory / f'{number:02d}_{name}.png', dpi=120)
        plt.close(fig)
    corr = frame.corr(method='spearman')
    fig, ax = plt.subplots(figsize=(16, 15))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_xticks(range(len(frame.columns)), frame.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(frame.columns)), frame.columns, fontsize=6)
    fig.colorbar(im, ax=ax, shrink=.6, label='Spearman descriptivo; sin criterio de selección')
    ax.set_title('Originales y nuevas representaciones: asociación marginal')
    fig.tight_layout(); fig.savefig(directory/'00_correlaciones.png', dpi=140); plt.close(fig)


def run_diagnostic(run_id=None):
    data, assignment, baselines, sources = load_context()
    # Detener antes de persistir resultados si cualquier contrato o prueba falla.
    checks = run_checks(data)
    frame = transform_features(data, FeatureConfig(FAMILIES))
    run_id = run_id or datetime.now(timezone.utc).strftime('FE_DISENO_%Y%m%d_%H%M%S_%f')
    assert run_id.startswith('FE_DISENO_') and Path(run_id).name == run_id
    out = PHASE / '00_resultados' / run_id
    out.mkdir(parents=True)
    config = {name: {**cfg.to_dict(), 'features': feature_names(cfg), 'n_features': len(feature_names(cfg))}
              for name, cfg in configurations().items()}
    save_json(out / 'configuraciones.json', config)
    cat = catalogue(); cat['dtype_observado'] = [str(frame[c].dtype) for c in cat.nombre]
    save_json(out / 'catalogo_features.json', cat.to_dict(orient='records'))
    reports = tables(data, frame)
    reports['metricas_descriptivas'] = reports['metricas_por_segmento'].query("segmento == 'Global'").reset_index(drop=True)
    reports['metricas_controles'] = checks
    reports['metricas_referencias'] = baselines
    pairs, exact, _ = redundancies(frame)
    reports['metricas_correlaciones_altas'] = pairs
    reports['metricas_redundancias'] = exact
    anomaly = []
    for name in ['ES_EDAD_80', 'ES_PICO_LLAMADAS_ANTERIORES']:
        for value in [0, 1]:
            mask = frame[name].eq(value).to_numpy()
            anomaly.append({'indicador': name, 'valor': value, 'n': int(mask.sum()),
                            'positivos': int(data.RECARGA.to_numpy()[mask].sum()),
                            'tasa_recarga': float(data.RECARGA.to_numpy()[mask].mean()),
                            'prop_desarrollo': float(mask.mean())})
    reports['metricas_anomalias'] = pd.DataFrame(anomaly)
    sensitivity = []
    for flag, group in [(1, 'Pico de llamadas anteriores'), (0, 'Fuera del pico')]:
        mask = frame.ES_PICO_LLAMADAS_ANTERIORES.eq(flag).to_numpy()
        for c in ['DELTA_SEGUNDOS', 'DELTA_LOG_SEGUNDOS', 'TOTAL_SEGUNDOS', 'PROP_SEGUNDOS_ACTUALES']:
            sensitivity.append({'nombre': c, 'estrato': group, **describe(frame[c].iloc[np.flatnonzero(mask)], data.RECARGA.to_numpy()[mask])})
    reports['metricas_sensibilidad_pico'] = pd.DataFrame(sensitivity)
    for name, table in reports.items():
        table.to_csv(out / f'{name}.csv', index=False, float_format='%.17g')
    plots(data, frame, reports, out)
    for path, expected in sources.items():
        assert digest(ROOT/path) == expected, path
    notebook = PHASE / 'notebooks/01_diseno_features.ipynb'
    nb = json.loads(notebook.read_text(encoding='utf-8'))
    nb_source = json.dumps([(c['cell_type'], c['source']) for c in nb['cells']], ensure_ascii=False).encode('utf-8')
    manifest = {'run_id': run_id, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
                'source_train': '00_data/split_80_20/train.csv', 'rows': len(data), 'features_original': list(ORIGINALS),
                'sources': sources, 'historical_folds_file': '05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv',
                'fold_assignment_sha256': sha256(assignment[['ID', 'RECARGA', 'fold']].to_csv(index=False).encode()).hexdigest(),
                'historical_fold_counts': {str(k): int(v) for k, v in assignment.fold.value_counts().sort_index().items()},
                'peak': {'value': PEAK, 'atol': PEAK_ATOL, 'rtol': 0, 'expected_n': 49225},
                'age80_expected_n': 35296, 'checks_passed': len(checks), 'feature_counts': {k:v['n_features'] for k,v in config.items()},
                'new_model_fit_count': 0, 'holdout_used': False, 'kaggle_test_used': False,
                'original_full_train_used': False, 'feature_selection_performed': False,
                'families_selected_from_diagnostics': False, 'submission_performed': False,
                'data_derived_per_row_persisted': False,
                'versions': {n: version(n) for n in ['numpy', 'pandas', 'scipy', 'matplotlib', 'nbformat']},
                'code_hashes': {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted((PHASE/'soporte').glob('*.py'))},
                'notebook_source_sha256': sha256(nb_source).hexdigest(),
                'artifact_hashes': {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    save_json(out/'manifiesto.json', manifest)
    print(f'Diagnóstico terminado: {out.relative_to(ROOT)}; {len(checks)} controles PASS; cero modelos entrenados.', flush=True)
    return out


def verify_run(out):
    out = Path(out)
    manifest = json.loads((out/'manifiesto.json').read_text(encoding='utf-8'))
    for name, expected in manifest['sources'].items():
        assert digest(ROOT/name) == expected, name
    for name, expected in manifest['code_hashes'].items():
        assert digest(ROOT/name) == expected, name
    for name, expected in manifest['artifact_hashes'].items():
        assert digest(out/name) == expected, name
    nb = json.loads((PHASE/'notebooks/01_diseno_features.ipynb').read_text(encoding='utf-8'))
    source = json.dumps([(c['cell_type'], c['source']) for c in nb['cells']], ensure_ascii=False).encode('utf-8')
    assert sha256(source).hexdigest() == manifest['notebook_source_sha256']
    checks = pd.read_csv(out/'metricas_controles.csv')
    assert checks.estado.eq('PASS').all() and len(checks) == manifest['checks_passed']
    assert manifest['new_model_fit_count'] == 0
    for key in ['holdout_used', 'kaggle_test_used', 'original_full_train_used', 'submission_performed']:
        assert manifest[key] is False
    return manifest
