"""Análisis descriptivo de predicciones congeladas; nunca entrena ni combina modelos."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss, roc_auc_score, roc_curve

from benchmark_mlp import ROOT, PHASE, CONFIG, digest, load_json, save_json, relative
sys.path.insert(0, str(ROOT / '05_Evaluacion_errores_SUB_001'))
from metricas_oof import metricas_segmento, calcular_informes


def masks(data):
    result = {'General': np.ones(len(data), dtype=bool),
              'Nuevos': data.ANTIG.le(3).to_numpy(),
              'Medios': (data.ANTIG.gt(3) & data.ANTIG.le(12)).to_numpy(),
              'Antiguos': data.ANTIG.gt(12).to_numpy(),
              'EDAD=80': data.EDAD.eq(80).to_numpy(), 'Otras edades': data.EDAD.ne(80).to_numpy()}
    for age in ['EDAD=80', 'Otras edades']:
        for tenure in ['Nuevos', 'Medios', 'Antiguos']:
            result[f'{age} | {tenure}'] = result[age] & result[tenure]
    return result


def individual_loss(y, p):
    p = np.clip(p, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def correlation(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def make_plots(out, data, fold_metrics, summary, segments, correlations, histories):
    plots = out / 'graficos'
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi': 120, 'font.size': 9})
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(plots / name, bbox_inches='tight')
        plt.close(fig)
    mlps = list(CONFIG['architectures'])
    fig, axes = plt.subplots(3, 5, figsize=(19, 10), sharex=True)
    for i, name in enumerate(mlps):
        for j, fold in enumerate(range(1, 6)):
            ax = axes[i, j]
            part = histories.loc[histories.modelo.eq(name) & histories.fold.eq(fold) & histories.etapa.eq('seleccion_interna')]
            chosen = fold_metrics.loc[fold_metrics.modelo.eq(name) & fold_metrics.fold.eq(fold), 'epocas_seleccionadas'].iloc[0]
            ax.plot(part.epoca, part.loss_ajuste_eval, label='Ajuste interno, eval')
            ax.plot(part.epoca, part.loss_validacion_interna, label='Validación interna')
            ax.axvline(chosen, color='gray', linestyle=':', label='Época elegida')
            ax.set(title=f'{name} · fold {fold}', xlabel='Época', ylabel='BCE')
    axes[0, 0].legend(fontsize=6)
    finish(fig, '01_convergencia_interna.png')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, mlps):
        for fold in range(1, 6):
            part = histories.loc[histories.modelo.eq(name) & histories.fold.eq(fold) & histories.etapa.eq('reajuste_externo')]
            ax.plot(part.epoca, part.loss_online_dropout, label=f'Fold {fold}')
        ax.set(title=f'{name}: reajuste externo', xlabel='Época', ylabel='BCE online con dropout')
        ax.legend(fontsize=7)
    finish(fig, '02_reajuste_externo.png')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for name in summary.modelo:
        part = fold_metrics.loc[fold_metrics.modelo.eq(name)]
        axes[0].plot(part.fold, part.auc_validacion, marker='o', label=name)
        fpr, tpr, _ = roc_curve(data.RECARGA, data[name])
        axes[1].plot(fpr, tpr, label=name)
    axes[0].set(xlabel='Fold externo', ylabel='ROC AUC', title='Validación en folds comunes', xticks=range(1, 6))
    axes[1].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].set(xlabel='FPR', ylabel='TPR', title='ROC OOF agrupada')
    for ax in axes:
        ax.legend(fontsize=7)
    finish(fig, '03_roc_comparativa.png')
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in summary.modelo:
        actual, predicted = calibration_curve(data.RECARGA, data[name], n_bins=10, strategy='quantile')
        axes[0].plot(predicted, actual, marker='.', label=name)
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[0].set(xlabel='Probabilidad media por decil', ylabel='Frecuencia observada', title='Calibración OOF descriptiva')
    axes[0].legend(fontsize=7)
    indexed = summary.set_index('modelo')
    axes[1].barh(indexed.index, indexed.brecha_media)
    axes[1].axvline(0, color='gray', linewidth=1)
    axes[1].set(xlabel='AUC ajuste − AUC validación, media', title='Brecha resustitutiva; no prueba formal de sobreajuste')
    finish(fig, '04_calibracion_y_brecha.png')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, name in zip(axes, mlps):
        for actual in [0, 1]:
            ax.hist(data.loc[data.RECARGA.eq(actual), name], bins=np.linspace(0, 1, 31), density=True,
                    alpha=.5, label=f'RECARGA={actual}')
        ax.set(title=name, xlabel='Probabilidad OOF', ylabel='Densidad por clase')
        ax.legend()
    finish(fig, '05_distribuciones_probabilidades.png')
    pivot = segments.pivot(index='segmento', columns='modelo', values='roc_auc').reindex(
        ['Nuevos', 'Medios', 'Antiguos', 'EDAD=80', 'Otras edades'] + [f'{a} | {t}' for a in ['EDAD=80', 'Otras edades'] for t in ['Nuevos', 'Medios', 'Antiguos']])
    fig, ax = plt.subplots(figsize=(11, 8))
    image = ax.imshow(pivot.to_numpy(), aspect='auto', vmin=.5, vmax=1, cmap='viridis')
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=25, ha='right')
    ax.set_yticks(range(len(pivot)), pivot.index)
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            value = pivot.iloc[i, j]
            ax.text(j, i, f'{value:.3f}' if np.isfinite(value) else 'ND', ha='center', va='center', fontsize=8, color='white' if value < .82 else 'black')
    ax.set_title('ROC AUC OOF dentro de cada población; escalas poblacionales distintas')
    fig.colorbar(image, ax=ax, label='ROC AUC')
    finish(fig, '06_auc_poblaciones.png')
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(correlations, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(len(correlations)), correlations.columns, rotation=35, ha='right')
    ax.set_yticks(range(len(correlations)), correlations.index)
    for i in range(len(correlations)):
        for j in range(len(correlations)):
            ax.text(j, i, f'{correlations.iloc[i,j]:.3f}', ha='center', va='center', fontsize=7)
    fig.colorbar(image, ax=ax, label='Pearson entre probabilidades OOF')
    ax.set_title('Acuerdo global; menor correlación no demuestra utilidad de una mezcla')
    finish(fig, '07_correlaciones_oof.png')


def analyze(out):
    out = Path(out).resolve()
    assert load_json(out / 'configuracion.json') == CONFIG
    data = pd.read_csv(out / 'predicciones_oof.csv', float_precision='round_trip')
    folds = pd.read_csv(out / 'metricas_por_fold.csv')
    histories = pd.read_csv(out / 'historiales_entrenamiento.csv')
    model_names = [*CONFIG['architectures'], 'LGB_06', 'CAT_07', 'XGBP_06', 'RandomForest_300']
    assert len(data) == 117043 and data.ID.is_unique and len(folds) == 35
    assert np.array_equal(data.row_index, np.arange(len(data)))
    y = data.RECARGA.to_numpy()
    summary = folds.groupby('modelo', sort=False).agg(
        auc_cv_media=('auc_validacion', 'mean'), auc_cv_std=('auc_validacion', 'std'),
        auc_cv_min=('auc_validacion', 'min'), auc_cv_max=('auc_validacion', 'max'),
        auc_ajuste_media=('auc_ajuste', 'mean'), brecha_media=('brecha_auc', 'mean'),
        log_loss_media=('log_loss', 'mean'), brier_media=('brier_score', 'mean'),
        segundos_ajuste_total=('segundos_ajuste', 'sum'), segundos_total=('segundos_totales', 'sum')).reset_index()
    for name in model_names:
        p = data[name].to_numpy()
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        for fold in range(1, 6):
            v = data.fold.eq(fold)
            record = folds.loc[folds.modelo.eq(name) & folds.fold.eq(fold)].iloc[0]
            assert np.isclose(roc_auc_score(y[v], p[v]), record.auc_validacion, atol=1e-12, rtol=0)
        chosen = summary.modelo.eq(name)
        summary.loc[chosen, 'auc_oof_agrupado'] = roc_auc_score(y, p)
        summary.loc[chosen, 'log_loss_oof'] = log_loss(y, p, labels=[0, 1])
        summary.loc[chosen, 'brier_oof'] = np.mean((p - y) ** 2)
        summary.loc[chosen, 'muestra_auc_ajuste'] = 'Todo el entrenamiento externo de cada fold (~93634 filas), dropout inactivo si MLP'
        summary.loc[chosen, 'origen_tiempo'] = 'actual; incluye selección interna y reajuste' if name.startswith('MLP') else 'histórico; hardware/fecha distintos'
        if name.startswith('MLP'):
            selected = folds.loc[folds.modelo.eq(name)].sort_values('fold')
            summary.loc[chosen, 'epocas_por_fold'] = ','.join(selected.epocas_seleccionadas.astype(int).astype(str))
    summary = summary.sort_values('auc_cv_media', ascending=False)
    summary.to_csv(out / 'comparacion_general.csv', index=False)
    groups = masks(data)
    segment_records, segment_fold_records, pair_decompositions = [], [], []
    for name in model_names:
        diagnostic = data[['RECARGA', 'EDAD', 'ANTIG', 'fold']].copy()
        diagnostic['probabilidad'] = data[name]
        for segment, mask in groups.items():
            record = metricas_segmento(diagnostic.loc[mask], segment)
            record['modelo'] = name
            record['prevalencia'] = record['tasa_recarga']
            segment_records.append(record)
            for fold in range(1, 6):
                fm = mask & data.fold.eq(fold).to_numpy()
                record = metricas_segmento(diagnostic.loc[fm], segment)
                record.update(modelo=name, fold=fold)
                segment_fold_records.append(record)
        # Reutiliza el diagnóstico común para separar discriminación dentro/entre poblaciones.
        reports = calcular_informes(diagnostic)
        decomp = reports['descomposicion_auc'].copy()
        decomp['modelo'] = name
        pair_decompositions.append(decomp)
    segments = pd.DataFrame(segment_records)
    segment_folds = pd.DataFrame(segment_fold_records)
    stability = segment_folds.groupby(['modelo', 'segmento']).agg(
        auc_fold_media=('roc_auc', 'mean'), auc_fold_std=('roc_auc', 'std'), folds_con_auc=('roc_auc', 'count')).reset_index()
    segments = segments.merge(stability, on=['modelo', 'segmento'], validate='one_to_one')
    segments.to_csv(out / 'metricas_por_segmento.csv', index=False)
    segment_folds.to_csv(out / 'metricas_segmentos_por_fold.csv', index=False)
    pd.concat(pair_decompositions, ignore_index=True).to_csv(out / 'metricas_descomposicion_auc.csv', index=False)
    paired_auc = folds.pivot(index='fold', columns='modelo', values='auc_validacion')
    paired_records = []
    for name in model_names:
        delta = paired_auc[name] - paired_auc['XGBP_06']
        paired_records.append({'modelo': name, 'referencia': 'XGBP_06', 'delta_auc_media': delta.mean(),
                               'delta_auc_std': delta.std(), 'delta_auc_min': delta.min(),
                               'delta_auc_max': delta.max(), 'folds_gana': int(delta.gt(0).sum())})
    pd.DataFrame(paired_records).to_csv(out / 'diferencias_pareadas_vs_XGBP_06.csv', index=False)
    correlations = data[model_names].corr()
    correlations.rename_axis('modelo').to_csv(out / 'metricas_correlaciones_oof.csv')
    complement, disagreements = [], []
    for mlp in CONFIG['architectures']:
        for tree in ['XGBP_06', 'CAT_07', 'LGB_06']:
            a, b = data[mlp].to_numpy(), data[tree].to_numpy()
            difference = a - b
            loss_delta = individual_loss(y, a) - individual_loss(y, b)
            for segment, mask in groups.items():
                selected = np.flatnonzero(mask)
                absolute = np.abs(difference[mask])
                complement.append({'mlp': mlp, 'arbol': tree, 'segmento': segment, 'n': len(selected),
                    'correlacion_pearson': correlation(a[mask], b[mask]),
                    'correlacion_spearman': pd.Series(a[mask]).corr(pd.Series(b[mask]), method='spearman'),
                    'correlacion_residuos': correlation(y[mask] - a[mask], y[mask] - b[mask]),
                    'diferencia_media_prob': float(difference[mask].mean()),
                    'diferencia_absoluta_media': float(absolute.mean()),
                    'diferencia_absoluta_p95': float(np.quantile(absolute, .95)),
                    'desacuerdo_umbral_05': float(np.mean((a[mask] >= .5) != (b[mask] >= .5))),
                    'delta_log_loss_mlp_menos_arbol': float(loss_delta[mask].mean()),
                    'delta_brier_mlp_menos_arbol': float(np.mean((a[mask] - y[mask]) ** 2 - (b[mask] - y[mask]) ** 2)),
                    'fraccion_casos_menor_loss_mlp': float(np.mean(loss_delta[mask] < 0))})
            top = np.argsort(-np.abs(difference), kind='stable')[:100]
            cases = data.iloc[top][['row_index', 'ID', 'RECARGA', 'EDAD', 'ANTIG', 'fold']].copy()
            cases['mlp'], cases['arbol'] = mlp, tree
            cases['prob_mlp'], cases['prob_arbol'] = a[top], b[top]
            cases['diferencia_prob'] = difference[top]
            cases['delta_log_loss'] = loss_delta[top]
            disagreements.append(cases)
    pd.DataFrame(complement).to_csv(out / 'metricas_complementariedad.csv', index=False)
    pd.concat(disagreements, ignore_index=True).to_csv(out / 'casos_mayor_desacuerdo.csv', index=False)
    distribution = []
    calibration = []
    for name in model_names:
        p = data[name].to_numpy()
        for segment, mask in groups.items():
            q = np.quantile(p[mask], [0, .01, .1, .5, .9, .99, 1])
            distribution.append({'modelo': name, 'segmento': segment, 'n': int(mask.sum()),
                                 **dict(zip(['min', 'p01', 'p10', 'mediana', 'p90', 'p99', 'max'], q)),
                                 'fraccion_p_menor_001': float(np.mean(p[mask] < .01)),
                                 'fraccion_p_mayor_099': float(np.mean(p[mask] > .99))})
        bins = pd.qcut(p, 10, labels=False, duplicates='drop')
        tmp = pd.DataFrame({'bin': bins, 'RECARGA': y, 'probabilidad': p})
        table = tmp.groupby('bin').agg(n=('RECARGA', 'size'), probabilidad=('probabilidad', 'mean'),
                                      prevalencia=('RECARGA', 'mean')).reset_index()
        table['modelo'] = name
        calibration.append(table)
    pd.DataFrame(distribution).to_csv(out / 'metricas_distribuciones.csv', index=False)
    pd.concat(calibration, ignore_index=True).to_csv(out / 'metricas_calibracion.csv', index=False)
    convergence = []
    for name in CONFIG['architectures']:
        for fold in range(1, 6):
            h = histories.loc[histories.modelo.eq(name) & histories.fold.eq(fold) & histories.etapa.eq('seleccion_interna')]
            m = folds.loc[folds.modelo.eq(name) & folds.fold.eq(fold)].iloc[0]
            chosen = h.loc[h.epoca.eq(m.epocas_seleccionadas)].iloc[0]
            convergence.append({'modelo': name, 'fold': fold, 'epocas_ejecutadas': len(h),
                'epoca_elegida': int(m.epocas_seleccionadas), 'llega_limite': len(h) == CONFIG['max_epochs'],
                'loss_interna_inicial': h.iloc[0].loss_validacion_interna,
                'loss_interna_mejor': chosen.loss_validacion_interna,
                'loss_interna_final': h.iloc[-1].loss_validacion_interna,
                'loss_ajuste_en_epoca_elegida': chosen.loss_ajuste_eval,
                'brecha_BCE_interna_elegida': chosen.loss_validacion_interna - chosen.loss_ajuste_eval,
                'empeoramiento_desde_mejor': h.iloc[-1].loss_validacion_interna - chosen.loss_validacion_interna,
                'loss_finitas': bool(np.isfinite(h[['loss_online_dropout', 'loss_ajuste_eval', 'loss_validacion_interna']]).all().all())})
    pd.DataFrame(convergence).to_csv(out / 'metricas_convergencia.csv', index=False)
    make_plots(out, data, folds, summary, segments, correlations, histories)
    print(summary[['modelo', 'auc_cv_media', 'auc_cv_std', 'auc_oof_agrupado', 'log_loss_oof', 'brier_oof']].to_string(index=False))
    return summary, segments


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    directory = args.run or PHASE / '00_resultados/MLP_20261130_025939_587466'
    analyze(directory)
