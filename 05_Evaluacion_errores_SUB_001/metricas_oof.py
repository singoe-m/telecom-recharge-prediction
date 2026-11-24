"""Diagnostic metrics on frozen OOF probabilities. No model fitting or optimization."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, log_loss, roc_auc_score

IMBALANCE_LIMIT = 0.20
FIXED_THRESHOLD = 0.5
POSITIVE_CLASS = 1


def metricas_segmento(frame, name):
    y = frame['RECARGA'].to_numpy(dtype=int)
    p = frame['probabilidad'].to_numpy(dtype=float)
    n = len(y)
    positives, negatives = int((y == 1).sum()), int((y == 0).sum())
    q = positives / n if n else np.nan
    tn, fp, fn, tp = confusion_matrix(y, p >= FIXED_THRESHOLD, labels=[0, 1]).ravel()
    sensitivity = tp / positives if positives else np.nan
    specificity = tn / negatives if negatives else np.nan
    both = positives > 0 and negatives > 0
    minority = 0 if negatives <= positives else 1
    minority_count = min(positives, negatives)
    minority_prevalence = minority_count / n if n else np.nan
    strong_imbalance = bool(both and minority_prevalence <= IMBALANCE_LIMIT)
    minority_y = (y == minority).astype(int)
    minority_score = p if minority == 1 else 1 - p
    ap = float(average_precision_score(minority_y, minority_score)) if strong_imbalance else np.nan
    brier_reference = q * (1 - q) if n else np.nan
    log_reference = float(-(q * np.log(q) + (1 - q) * np.log1p(-q))) if both else (0.0 if n else np.nan)
    brier = float(np.mean((p - y) ** 2)) if n else np.nan
    state = ('Sin ambas clases; AUC no definido' if not both else
             'Pocos casos de alguna clase; lectura cautelosa' if minority_count < 30 else 'AUC definido')
    return {
        'segmento': name, 'n': n, 'positivos': positives, 'negativos': negatives,
        'tasa_recarga': q, 'probabilidades_distintas': len(np.unique(p)),
        'roc_auc': float(roc_auc_score(y, p)) if both else np.nan,
        'sensibilidad': sensitivity, 'especificidad': specificity,
        'balanced_accuracy': (sensitivity + specificity) / 2 if both else np.nan,
        'log_loss': float(log_loss(y, p, labels=[0, 1])) if n else np.nan,
        'brier_score': brier,
        'brier_ref_prevalencia': brier_reference,
        'log_loss_ref_prevalencia': log_reference,
        'brier_skill_descriptivo': 1 - brier / brier_reference if both else np.nan,
        'umbral': FIXED_THRESHOLD, 'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
        'FPR': fp / negatives if negatives else np.nan,
        'FNR': fn / positives if positives else np.nan,
        'desbalance_fuerte': strong_imbalance, 'clase_minoritaria': minority if n else np.nan,
        'prevalencia_minoritaria': minority_prevalence,
        'pr_ap_minoritaria': ap,
        'ap_sobre_referencia': ap / minority_prevalence if strong_imbalance else np.nan,
        'estado': state,
    }


def grupos(frame):
    age = ['EDAD=80', 'Otras edades']
    tenure = ['Nuevos', 'Medios', 'Antiguos']
    return ([('Train de desarrollo OOF', frame)]
            + [(name, frame.loc[frame['grupo_edad'].eq(name)]) for name in age]
            + [(name, frame.loc[frame['grupo_antig'].eq(name)]) for name in tenure]
            + [(f'{a} | {t}', frame.loc[frame['grupo_edad'].eq(a) & frame['grupo_antig'].eq(t)])
               for a in age for t in tenure])


def auc_entre_pares(positive_scores, negative_scores):
    """P(score+ > score-) + 0.5 P(tie), without constructing a quadratic matrix."""
    if not len(positive_scores) or not len(negative_scores):
        return np.nan
    ordered_negative = np.sort(negative_scores)
    lower = np.searchsorted(ordered_negative, positive_scores, side='left')
    upper = np.searchsorted(ordered_negative, positive_scores, side='right')
    return float(np.sum(lower + (upper - lower) * 0.5) / (len(positive_scores) * len(negative_scores)))


def descomponer_auc(frame, column, dimension, fold='OOF agrupado'):
    positive_n = int(frame['RECARGA'].eq(1).sum())
    negative_n = int(frame['RECARGA'].eq(0).sum())
    if not positive_n or not negative_n:
        raise ValueError('La descomposición general requiere ambas clases.')
    labels = list(pd.unique(frame[column]))
    records = []
    for pos_label in labels:
        p_pos = frame.loc[frame[column].eq(pos_label) & frame['RECARGA'].eq(1), 'probabilidad'].to_numpy()
        for neg_label in labels:
            p_neg = frame.loc[frame[column].eq(neg_label) & frame['RECARGA'].eq(0), 'probabilidad'].to_numpy()
            pairs = len(p_pos) * len(p_neg)
            auc = auc_entre_pares(p_pos, p_neg)
            weight = pairs / (positive_n * negative_n)
            records.append({'dimension': dimension, 'fold': fold,
                            'segmento_positivo': str(pos_label), 'segmento_negativo': str(neg_label),
                            'tipo': 'Dentro' if pos_label == neg_label else 'Entre',
                            'pares': pairs, 'peso_pares': weight, 'auc_pares': auc,
                            'contribucion_auc': weight * auc if pairs else 0.0})
    table = pd.DataFrame(records)
    overall = float(roc_auc_score(frame['RECARGA'], frame['probabilidad']))
    assert np.isclose(table['peso_pares'].sum(), 1, atol=1e-12, rtol=0)
    assert np.isclose(table['contribucion_auc'].sum(), overall, atol=1e-12, rtol=0)
    summary = []
    for kind in ['Dentro', 'Entre']:
        selected = table.loc[table['tipo'].eq(kind)]
        weight, contribution = selected['peso_pares'].sum(), selected['contribucion_auc'].sum()
        summary.append({'dimension': dimension, 'fold': fold, 'tipo': kind,
                        'peso_pares': weight, 'auc_condicional': contribution / weight if weight else np.nan,
                        'contribucion_auc_global': contribution, 'auc_global': overall})
    return table, pd.DataFrame(summary)


def calcular_informes(diagnostic):
    data = diagnostic.copy()
    data['grupo_edad'] = np.where(data['EDAD'].eq(80), 'EDAD=80', 'Otras edades')
    data['grupo_antig'] = pd.cut(data['ANTIG'], [-np.inf, 3, 12, np.inf],
                                labels=['Nuevos', 'Medios', 'Antiguos'])
    data['grupo_cruzado'] = data['grupo_edad'].astype(str) + ' | ' + data['grupo_antig'].astype(str)
    general = pd.DataFrame([metricas_segmento(f, n) for n, f in grupos(data)]).set_index('segmento')
    fold_metrics = []
    for name, group in grupos(data):
        for fold in sorted(data['fold'].unique()):
            item = metricas_segmento(group.loc[group['fold'].eq(fold)], name)
            item['fold'] = int(fold)
            fold_metrics.append(item)
    fold_metrics = pd.DataFrame(fold_metrics)
    pairs, decompositions = [], []
    for column, dimension in [('grupo_edad', 'Edad'), ('grupo_antig', 'Antigüedad'), ('grupo_cruzado', 'Edad × antigüedad')]:
        pair, summary = descomponer_auc(data, column, dimension)
        pairs.append(pair)
        decompositions.append(summary)
        for fold, group in data.groupby('fold'):
            pair, summary = descomponer_auc(group, column, dimension, int(fold))
            pairs.append(pair)
            decompositions.append(summary)
    return {'metricas_segmentos': general, 'metricas_por_fold': fold_metrics,
            'pares_auc': pd.concat(pairs, ignore_index=True),
            'descomposicion_auc': pd.concat(decompositions, ignore_index=True)}
