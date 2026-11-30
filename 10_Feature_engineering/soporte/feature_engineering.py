"""Representaciones deterministas por fila. Sin etiquetas, ajuste o estado aprendido."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

ORIGINALS = (
    'EDAD', 'LINEAS_POST', 'LINEAS_PRE', 'RECARGA_ANTERIOR', 'ANTIG',
    'SEGUNDOS_TRAFICO_ACTUAL', 'SEGUNDOS_TRAFICO_ANTERIOR',
    'MB_TRAFICO_ACTUAL', 'MB_TRAFICO_ANTERIOR', 'SEXO_M', 'SEXO_ND',
    'TECNOLOGIA_TRAFICO_3G', 'TECNOLOGIA_TRAFICO_4G', 'CANAL_VENTA_AG_LOW',
)
FAMILIES = ('F01', 'F02', 'F03', 'F04', 'F05', 'F06', 'F07')
LOG_SOURCES = ('SEGUNDOS_TRAFICO_ACTUAL', 'SEGUNDOS_TRAFICO_ANTERIOR',
               'MB_TRAFICO_ACTUAL', 'MB_TRAFICO_ANTERIOR', 'RECARGA_ANTERIOR', 'ANTIG')
TRAFFIC = LOG_SOURCES[:4]
PEAK, PEAK_ATOL = 28938.672875, 0.000001

HYPOTHESES = {
    'F00': 'Información original disponible; referencia para nuevas representaciones.',
    'F01': 'La concentración en edad 80 podría identificar una población o procesamiento particular.',
    'F02': 'La concentración decimal podría identificar un mecanismo previo asociado a baja antigüedad.',
    'F03': 'Las transiciones de actividad podrían diferenciar perfiles con igual consumo de un período.',
    'F04': 'El signo y magnitud del cambio podrían facilitar relaciones temporales no lineales.',
    'F05': 'La asociación de actividad y canal con recarga podría variar con antigüedad y edad 80.',
    'F06': 'La intensidad y composición temporal podrían representar actividad más eficientemente.',
    'F07': 'La compresión de colas podría facilitar el aprendizaje neuronal; utilidad sin evaluar.',
}
PEAK_LIMIT = ('El valor concentrado de llamadas anteriores tiene origen y disponibilidad temporal no documentados; '
              'puede distorsionar la lectura como consumo real.')
LIMITS = {
    'F00': 'No establece causalidad; disponibilidad temporal según diccionario, sin fechas de corte verificadas.',
    'F01': 'No distingue edad literal, tope o código; no sustituye EDAD.',
    'F02': 'No demuestra imputación; tolerancia histórica fija, no estimada de la muestra.',
    'F03': 'Cero se interpreta como valor registrado; no demuestra ausencia real de servicio. ' + PEAK_LIMIT,
    'F04': 'Cambio registrado, no necesariamente cambio real de conducta. ' + PEAK_LIMIT,
    'F05': 'Interacciones descriptivas, sin efecto causal; algunas poblaciones pueden ser pequeñas o constantes.',
    'F06': 'Proporción 0 mezcla inactividad total y consumo exclusivamente anterior; revisar originales. ' + PEAK_LIMIT,
    'F07': 'Solo dominio no negativo; compresión monotónica sin nueva información ni prueba de mejora.',
}


@dataclass(frozen=True)
class FeatureConfig:
    families: tuple[str, ...] = ()
    f07_mode: str = 'add'

    def __post_init__(self):
        if self.f07_mode not in ('add', 'replace'):
            raise ValueError('f07_mode debe ser add o replace')
        if len(set(self.families)) != len(self.families) or not set(self.families) <= set(FAMILIES):
            raise ValueError('Familias desconocidas o repetidas')
        # El orden de salida depende de la definición, no del orden de activación.
        object.__setattr__(self, 'families', tuple(f for f in FAMILIES if f in self.families))

    def to_dict(self):
        return {'families': list(self.families), 'f07_mode': self.f07_mode}


def catalogue():
    records = []

    def add(name, family, formula, sources, dtype='uint8', kind='interacción explícita'):
        records.append({'nombre': name, 'familia': family, 'formula': formula,
                        'variables_originales': '|'.join(sources), 'dtype_previsto': dtype,
                        'representacion': kind, 'hipotesis': HYPOTHESES[family],
                        'limitaciones': LIMITS[family]})

    for name in ORIGINALS:
        add(name, 'F00', name, [name], 'dtype original', 'original')
    add('ES_EDAD_80', 'F01', '1[EDAD == 80]', ['EDAD'], kind='nueva representación')
    add('ES_PICO_LLAMADAS_ANTERIORES', 'F02',
        '1[np.isclose(SEGUNDOS_TRAFICO_ANTERIOR, 28938.672875, atol=0.000001, rtol=0)]',
        ['SEGUNDOS_TRAFICO_ANTERIOR'], kind='hipótesis de procesamiento previo')
    states = [('INACTIVIDAD_PERSISTENTE', '== 0', '== 0'),
              ('ACTIVACION', '== 0', '> 0'), ('DESACTIVACION', '> 0', '== 0'),
              ('ACTIVIDAD_PERSISTENTE', '> 0', '> 0')]
    for prefix, current, previous in [('LLAMADAS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
        for state, prior_condition, current_condition in states:
            add(f'{prefix}_{state}', 'F03', f'1[({previous} {prior_condition}) & ({current} {current_condition})]',
                [previous, current])
    for suffix, current, previous in [('SEGUNDOS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
        add(f'DELTA_{suffix}', 'F04', f'{current} - {previous}', [current, previous], 'float64', 'redundancia algebraica')
        add(f'DELTA_LOG_{suffix}', 'F04', f'np.log1p({current}) - np.log1p({previous})',
            [current, previous], 'float64', 'nueva representación')
    for name, expr in [('ES_NUEVO', 'ANTIG <= 3'), ('ES_MEDIO', '(ANTIG > 3) & (ANTIG <= 12)'),
                       ('ES_ANTIGUO', 'ANTIG > 12')]:
        add(name, 'F05', f'1[{expr}]', ['ANTIG'], kind='nueva representación')
    for source in ['RECARGA_ANTERIOR', 'MB_TRAFICO_ANTERIOR', 'SEGUNDOS_TRAFICO_ANTERIOR',
                   'MB_TRAFICO_ACTUAL', 'SEGUNDOS_TRAFICO_ACTUAL']:
        add(f'NUEVO_X_{source}_CERO', 'F05', f'1[(ANTIG <= 3) & ({source} == 0)]', ['ANTIG', source])
    for name, expr in [('NUEVO', 'ANTIG <= 3'), ('MEDIO', '(ANTIG > 3) & (ANTIG <= 12)')]:
        add(f'{name}_X_CANAL_AGENTES', 'F05', f'1[({expr}) & (CANAL_VENTA_AG_LOW == 1)]',
            ['ANTIG', 'CANAL_VENTA_AG_LOW'])
    add('EDAD_80_X_NUEVO', 'F05', '1[(EDAD == 80) & (ANTIG <= 3)]', ['EDAD', 'ANTIG'])
    for source in ['MB_TRAFICO_ANTERIOR', 'RECARGA_ANTERIOR']:
        add(f'EDAD_80_X_{source}_CERO', 'F05', f'1[(EDAD == 80) & ({source} == 0)]', ['EDAD', source])
    for suffix, current, previous in [('SEGUNDOS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
        add(f'TOTAL_{suffix}', 'F06', f'{current} + {previous}', [current, previous], 'float64', 'redundancia algebraica')
        add(f'PROP_{suffix}_ACTUALES', 'F06',
            f'{current} / ({current} + {previous}) si la suma > 0; 0 si la suma == 0',
            [current, previous], 'float64', 'nueva representación')
    add('N_ACTIVIDADES_POSITIVAS', 'F06', 'sum(1[x > 0] para x en las cuatro variables de tráfico)',
        list(TRAFFIC), 'uint8', 'redundancia algebraica')
    for source in LOG_SOURCES:
        add(f'LOG1P_{source}', 'F07', f'np.log1p({source})', [source], 'float64', 'nueva representación')
    table = pd.DataFrame(records)
    assert len(table) == 52 and table.nombre.is_unique
    return table


def feature_names(config=FeatureConfig()):
    cat = catalogue()
    keep = list(ORIGINALS)
    if 'F07' in config.families and config.f07_mode == 'replace':
        keep = [c for c in keep if c not in LOG_SOURCES]
    return keep + cat.loc[cat.familia.isin(config.families), 'nombre'].tolist()


def transform_features(frame, config=FeatureConfig()):
    """Devuelve solo predictores, conserva índice/orden y no modifica la entrada.

    NaN, infinitos, negativos o dominios binarios inválidos producen un error explícito.
    No se aprende imputación. Cualquier imputación futura debe ajustarse dentro del fold.
    """
    if frame.columns.duplicated().any():
        raise ValueError('Columnas de entrada duplicadas')
    missing = set(ORIGINALS) - set(frame.columns)
    if missing:
        raise ValueError(f'Faltan predictores: {sorted(missing)}')
    if not all(is_numeric_dtype(frame[c]) for c in ORIGINALS):
        raise ValueError('Los predictores deben ser numéricos')
    raw = frame.loc[:, ORIGINALS].copy()
    values = raw.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Se requieren predictores finitos, no nulos y no negativos')
    for c in ORIGINALS[9:]:
        if not raw[c].isin([0, 1]).all():
            raise ValueError(f'Indicador fuera de dominio: {c}')
    x = {c: raw[c].to_numpy(dtype=np.float64) for c in ORIGINALS}
    result = raw.copy()

    def put(name, value, binary=False):
        result[name] = np.asarray(value, dtype=np.uint8 if binary else np.float64)

    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            for family in config.families:
                if family == 'F01':
                    put('ES_EDAD_80', x['EDAD'] == 80, True)
                elif family == 'F02':
                    put('ES_PICO_LLAMADAS_ANTERIORES', np.isclose(x[TRAFFIC[1]], PEAK, atol=PEAK_ATOL, rtol=0), True)
                elif family == 'F03':
                    for prefix, cur, prev in [('LLAMADAS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
                        p, a = x[prev] > 0, x[cur] > 0
                        for label, mask in [('INACTIVIDAD_PERSISTENTE', ~p & ~a), ('ACTIVACION', ~p & a),
                                            ('DESACTIVACION', p & ~a), ('ACTIVIDAD_PERSISTENTE', p & a)]:
                            put(f'{prefix}_{label}', mask, True)
                elif family == 'F04':
                    for suffix, cur, prev in [('SEGUNDOS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
                        put(f'DELTA_{suffix}', x[cur] - x[prev])
                        put(f'DELTA_LOG_{suffix}', np.log1p(x[cur]) - np.log1p(x[prev]))
                elif family == 'F05':
                    new, mid, old = x['ANTIG'] <= 3, (x['ANTIG'] > 3) & (x['ANTIG'] <= 12), x['ANTIG'] > 12
                    for name, v in [('ES_NUEVO', new), ('ES_MEDIO', mid), ('ES_ANTIGUO', old)]:
                        put(name, v, True)
                    for source in ['RECARGA_ANTERIOR', TRAFFIC[3], TRAFFIC[1], TRAFFIC[2], TRAFFIC[0]]:
                        put(f'NUEVO_X_{source}_CERO', new & (x[source] == 0), True)
                    for name, mask in [('NUEVO', new), ('MEDIO', mid)]:
                        put(f'{name}_X_CANAL_AGENTES', mask & (x['CANAL_VENTA_AG_LOW'] == 1), True)
                    age80 = x['EDAD'] == 80
                    put('EDAD_80_X_NUEVO', age80 & new, True)
                    for source in [TRAFFIC[3], 'RECARGA_ANTERIOR']:
                        put(f'EDAD_80_X_{source}_CERO', age80 & (x[source] == 0), True)
                elif family == 'F06':
                    for suffix, cur, prev in [('SEGUNDOS', TRAFFIC[0], TRAFFIC[1]), ('MB', TRAFFIC[2], TRAFFIC[3])]:
                        total = x[cur] + x[prev]
                        put(f'TOTAL_{suffix}', total)
                        put(f'PROP_{suffix}_ACTUALES', np.divide(x[cur], total, out=np.zeros_like(total), where=total > 0))
                    put('N_ACTIVIDADES_POSITIVAS', np.sum([x[c] > 0 for c in TRAFFIC], axis=0), True)
                elif family == 'F07':
                    for c in LOG_SOURCES:
                        put(f'LOG1P_{c}', np.log1p(x[c]))
        except FloatingPointError as error:
            raise ValueError('Desbordamiento o cálculo inválido; no se recortan valores silenciosamente') from error
    output = result.loc[:, feature_names(config)]
    if not np.isfinite(output.to_numpy(dtype=np.float64)).all():
        raise ValueError('La transformación produjo un valor no finito')
    return output


def configurations():
    result = {'originales': FeatureConfig()}
    result.update({family: FeatureConfig((family,)) for family in FAMILIES})
    result['F07_replace'] = FeatureConfig(('F07',), 'replace')
    result['todas_add'] = FeatureConfig(FAMILIES)
    result['todas_replace'] = FeatureConfig(FAMILIES, 'replace')
    return result
