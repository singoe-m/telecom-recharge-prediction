"""Controles científicos y casos límite, consumidos por el notebook de diseño."""
from itertools import combinations

import numpy as np
import pandas as pd

from feature_engineering import (ORIGINALS, FAMILIES, LOG_SOURCES, TRAFFIC, PEAK,
                                 FeatureConfig, catalogue, configurations,
                                 feature_names, transform_features)


def run_checks(data):
    records = []

    def passed(name, detail, scope='sintético'):
        records.append({'control': name, 'estado': 'PASS', 'detalle': detail, 'muestra': scope})

    synthetic = pd.DataFrame(0.0, index=[9, 9, 2, 6, 1, 4, 8, 3], columns=ORIGINALS)
    synthetic['EDAD'] = [80, 79, 0, 80, 40, 20, 80, 80]
    synthetic['ANTIG'] = [0, 3, 3.1, 12, 12.1, 129, 2, 4]
    synthetic['CANAL_VENTA_AG_LOW'] = [0, 1, 1, 0, 1, 0, 1, 0]
    synthetic[TRAFFIC[1]] = [0, 0, 8, 8, PEAK, PEAK + 0.5e-6, PEAK + 2e-6, 1e200]
    synthetic[TRAFFIC[0]] = [0, 4, 0, 4, 2, 0, 1e-10, 1e200]
    synthetic[TRAFFIC[3]] = [0, 0, 4, 4, 0, 1, 2, 1e200]
    synthetic[TRAFFIC[2]] = [0, 8, 0, 8, 0, 0, 2, 1e200]
    before = synthetic.copy(deep=True)
    full = transform_features(synthetic, FeatureConfig(FAMILIES))
    pd.testing.assert_frame_equal(synthetic, before)
    pd.testing.assert_frame_equal(full.loc[:, ORIGINALS], synthetic)
    assert full.shape == (8, 52) and full.index.equals(synthetic.index)
    passed('No mutación, índice duplicado y orden', 'Entrada intacta; originales conservadas exactamente; 52 salidas')
    expected = ['INACTIVIDAD_PERSISTENTE', 'ACTIVACION', 'DESACTIVACION', 'ACTIVIDAD_PERSISTENTE']
    for prefix in ['LLAMADAS', 'MB']:
        cols = [f'{prefix}_{name}' for name in expected]
        np.testing.assert_array_equal(full[cols].iloc[:4].to_numpy(), np.eye(4, dtype=np.uint8))
        assert full[cols].sum(axis=1).eq(1).all()
    passed('Dirección anterior → actual', 'Cuatro transiciones comprobadas en llamadas y MB; suma exacta 1')
    assert full.ES_PICO_LLAMADAS_ANTERIORES.iloc[4:7].tolist() == [1, 1, 0]
    assert full[['ES_NUEVO', 'ES_MEDIO', 'ES_ANTIGUO']].sum(axis=1).eq(1).all()
    assert full.ES_NUEVO.tolist() == [1, 1, 0, 0, 0, 0, 1, 0]
    assert full.ES_MEDIO.tolist() == [0, 0, 1, 1, 0, 0, 0, 1]
    passed('Umbrales de anomalía y antigüedad', 'Cercanía atol=1e-6 y rtol=0; límites 3 y 12 incluidos correctamente')
    for suffix, cur, prev in [('SEGUNDOS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
        np.testing.assert_allclose(full[f'DELTA_{suffix}'], synthetic[cur] - synthetic[prev], rtol=0, atol=0)
        np.testing.assert_allclose(full[f'DELTA_LOG_{suffix}'], np.log1p(synthetic[cur]) - np.log1p(synthetic[prev]), rtol=0, atol=0)
        prop = full[f'PROP_{suffix}_ACTUALES']
        assert prop.between(0, 1).all() and prop.iloc[0] == 0 and prop.iloc[-1] == 0.5
        assert full[f'DELTA_{suffix}'].iloc[2] < 0 and full[f'DELTA_{suffix}'].iloc[1] > 0
    np.testing.assert_array_equal(full.N_ACTIVIDADES_POSITIVAS.iloc[:4], [0, 2, 2, 4])
    assert np.isfinite(full.to_numpy()).all()
    passed('Ceros, signo y extremos', 'Denominador 0 → proporción 0; signos conservados; 1e200 finito')
    for mode in ['add', 'replace']:
        for size in range(8):
            for subset in combinations(FAMILIES, size):
                config = FeatureConfig(subset, mode)
                out = transform_features(synthetic, config)
                names = feature_names(config)
                assert list(out.columns) == names and len(names) == len(set(names))
                pd.testing.assert_frame_equal(out, full[names])
                # Activación en orden inverso: mismo esquema y valores.
                pd.testing.assert_frame_equal(out, transform_features(synthetic, FeatureConfig(tuple(reversed(subset)), mode)))
    passed('Independencia de familias y modalidades', '128 subconjuntos × 2 modos; igualdad con columnas del diseño completo')
    replaced = transform_features(synthetic, FeatureConfig(FAMILIES, 'replace'))
    assert replaced.shape[1] == 46 and not set(LOG_SOURCES) & set(replaced.columns)
    assert transform_features(synthetic, FeatureConfig(('F07',), 'replace')).shape[1] == 14
    assert transform_features(synthetic).shape[1] == 14
    with_meta = synthetic.assign(ID=range(8), RECARGA=[0, 1] * 4)
    pd.testing.assert_frame_equal(full, transform_features(with_meta, FeatureConfig(FAMILIES)))
    pd.testing.assert_frame_equal(full, transform_features(with_meta.assign(RECARGA=1-with_meta.RECARGA), FeatureConfig(FAMILIES)))
    pd.testing.assert_frame_equal(full.iloc[[6, 1, 0]], transform_features(synthetic.iloc[[6, 1, 0]], FeatureConfig(FAMILIES)))
    passed('Sin ID, objetivo o estado aprendido', 'Etiquetas alteradas no cambian resultados; inferencia por fila y orden arbitrario')

    def reject(name, frame=None, config=None):
        try:
            transform_features(synthetic if frame is None else frame, config or FeatureConfig(FAMILIES))
        except ValueError:
            passed(name, 'Rechazo explícito; no se imputan o recortan observaciones')
        else:
            raise AssertionError(name)

    for name, value in [('NaN', np.nan), ('infinito', np.inf), ('negativo', -1)]:
        bad = synthetic.copy(); bad.iloc[0, 5] = value
        reject(f'Entrada {name}', bad)
    bad = synthetic.copy(); bad['CANAL_VENTA_AG_LOW'] = 2
    reject('Indicador inválido', bad)
    bad = synthetic.copy(); bad.loc[:, TRAFFIC[0]] = 1e308; bad.loc[:, TRAFFIC[1]] = 1e308
    reject('Desbordamiento de suma', bad)
    reject('Columna requerida ausente', synthetic.drop(columns=['EDAD']))
    reject('Nombres duplicados', pd.concat([synthetic, synthetic[['EDAD']]], axis=1))
    for args in [(('F08',), 'add'), (('F01', 'F01'), 'add'), ((), 'invalid')]:
        try:
            FeatureConfig(*args)
        except ValueError:
            passed('Configuración inválida ' + str(args), 'Rechazo explícito')
        else:
            raise AssertionError(args)
    # Controles sobre TODAS las observaciones elegibles.
    original = data.loc[:, ORIGINALS].copy(deep=True)
    all_features = transform_features(data, FeatureConfig(FAMILIES))
    pd.testing.assert_frame_equal(original, all_features.loc[:, ORIGINALS])
    pd.testing.assert_frame_equal(data.loc[:, ORIGINALS], original)
    assert all_features.index.equals(data.index) and len(data) == 117043
    assert not set(['ID', 'RECARGA']) & set(all_features.columns)
    assert all_features.columns.is_unique and np.isfinite(all_features.to_numpy(dtype=float)).all()
    assert int(all_features.ES_EDAD_80.sum()) == 35296
    assert int(all_features.ES_PICO_LLAMADAS_ANTERIORES.sum()) == 49225
    assert (all_features.ES_PICO_LLAMADAS_ANTERIORES <= all_features.ES_NUEVO).all()
    for prefix in ['LLAMADAS', 'MB']:
        assert all_features[[f'{prefix}_{name}' for name in expected]].sum(axis=1).eq(1).all()
    assert all_features[['ES_NUEVO', 'ES_MEDIO', 'ES_ANTIGUO']].sum(axis=1).eq(1).all()
    binary = catalogue().query("dtype_previsto == 'uint8'").nombre
    for c in binary:
        assert all_features[c].between(0, 4 if c == 'N_ACTIVIDADES_POSITIVAS' else 1).all()
    for suffix in ['SEGUNDOS', 'MB']:
        assert all_features[f'PROP_{suffix}_ACTUALES'].between(0, 1).all()
        assert all_features.loc[all_features[f'TOTAL_{suffix}'].eq(0), f'PROP_{suffix}_ACTUALES'].eq(0).all()
    passed('Calidad integral de desarrollo', '117043 filas; 52 columnas; dominios, exclusividad, originales, orden y finitud', 'desarrollo completo')
    passed('Frecuencias históricas', 'EDAD=80: 35296; pico: 49225, todos nuevos; sin cambiar tolerancia', 'desarrollo completo')
    for name, config in configurations().items():
        out = transform_features(data, config)
        pd.testing.assert_frame_equal(out, all_features[feature_names(config)])
    chunked = pd.concat([transform_features(data.iloc[ix], FeatureConfig(FAMILIES)) for ix in np.array_split(np.arange(1001), 7)])
    pd.testing.assert_frame_equal(chunked, all_features.iloc[:1001])
    passed('Esquemas y procesamiento por lotes', '11 configuraciones reproducibles; particionar las filas no altera transformaciones', 'desarrollo completo / 1001 filas')
    return pd.DataFrame(records)
