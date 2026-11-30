"""Búsqueda exploratoria de pesos globales sobre OOF congeladas, sin entrenar modelos."""
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import argparse
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark_mlp import ROOT, PHASE, digest, load_json, save_json, relative
from aporte_mlp_s import read_frozen, simple_metrics, bootstrap_primary, CONFIG as APORTE_CONFIG
from analisis_mlp import masks
sys.path.insert(0, str(ROOT / '05_Evaluacion_errores_SUB_001'))
from metricas_oof import metricas_segmento, calcular_informes

CONFIG = {
    'models': ['XGBP_06', 'MLP_S'], 'baseline_weight_mlp': 0.10,
    'formula': '(1 - w) * p_XGBP_06 + w * p_MLP_S',
    'criterion': 'max mean external fold ROC AUC; exact ties: min OOF log loss, then min w',
    'coarse_step': 0.05, 'fine_step': 0.01,
    'refine_local_peaks_within_auc': 0.0001,
    'refine_coarse_points_within_auc': 0.00005,
    'refinement_neighborhood': 0.05,
    'competitive_mean_auc_tolerance': 0.00001,
    'competitive_max_fold_regret': 0.00005,
    'recommendation': 'within mean AUC tolerance, require fold regret tolerance; min log loss, then min w. '
                      'If empty: within mean tolerance, min max fold regret, then min log loss, then min w.',
    'bootstrap': APORTE_CONFIG['bootstrap'],
    'uncertainty_scope': 'conditional on frozen OOF; does not correct weight/model selection bias or training uncertainty',
    'independent_validation': False, 'nested_cv': False,
}


def name(weight_percent):
    return f'XGBP_MLPS_{weight_percent:03d}pct'


def merge_regions(regions):
    result = []
    for left, right in sorted(regions):
        if result and left <= result[-1][1]:
            result[-1][1] = max(result[-1][1], right)
        else:
            result.append([left, right])
    return result


def refinement_regions(coarse):
    coarse = coarse.sort_values('weight_percent')
    scores = coarse.auc_cv_media.to_numpy()
    weights = coarse.weight_percent.to_numpy(dtype=int)
    best = float(scores.max())
    regions, reasons = [], []
    for i, (weight, score) in enumerate(zip(weights, scores)):
        local_peak = (i == 0 or score >= scores[i-1]) and (i == len(scores)-1 or score >= scores[i+1])
        reason = []
        if local_peak and best - score <= CONFIG['refine_local_peaks_within_auc']:
            reason.append('máximo local competitivo')
        if best - score <= CONFIG['refine_coarse_points_within_auc']:
            reason.append('punto grueso próximo al máximo')
        if reason:
            regions.append([max(0, int(weight)-5), min(100, int(weight)+5)])
            reasons.append({'weight_percent': int(weight), 'auc_cv_media': float(score), 'reason': '; '.join(reason)})
    assert regions
    return merge_regions(regions), reasons


def evaluate_weight(data, weight_percent, stage):
    weight = weight_percent / 100
    y = data.RECARGA.to_numpy()
    p = (1-weight) * data.XGBP_06.to_numpy() + weight * data.MLP_S.to_numpy()
    base = .9 * data.XGBP_06.to_numpy() + .1 * data.MLP_S.to_numpy()
    tree = data.XGBP_06.to_numpy()
    fold_records = []
    for fold in range(1, 6):
        ix = data.fold.eq(fold).to_numpy()
        current = simple_metrics(y[ix], p[ix])
        reference, tree_metrics = simple_metrics(y[ix], base[ix]), simple_metrics(y[ix], tree[ix])
        fold_records.append({'modelo': name(weight_percent), 'weight_percent': weight_percent,
            'peso_mlp': weight, 'etapa': stage, 'fold': fold, 'n': int(ix.sum()), **current,
            **{f'delta_{key}_vs_90_10': current[key] - reference[key] for key in current},
            'delta_auc_vs_xgb': current['roc_auc'] - tree_metrics['roc_auc']})
    table = pd.DataFrame(fold_records)
    overall, reference, tree_metrics = simple_metrics(y, p), simple_metrics(y, base), simple_metrics(y, tree)
    summary = {'modelo': name(weight_percent), 'weight_percent': weight_percent, 'peso_mlp': weight, 'etapa': stage,
        'auc_cv_media': float(table.roc_auc.mean()), 'auc_cv_std': float(table.roc_auc.std(ddof=1)),
        'auc_cv_min': float(table.roc_auc.min()), 'auc_cv_max': float(table.roc_auc.max()),
        'auc_oof': overall['roc_auc'], 'log_loss_oof': overall['log_loss'], 'brier_oof': overall['brier_score'],
        'log_loss_cv_media': float(table.log_loss.mean()), 'brier_cv_media': float(table.brier_score.mean()),
        'delta_auc_cv_vs_90_10': float(table.delta_roc_auc_vs_90_10.mean()),
        'delta_auc_cv_vs_xgb': float(table.delta_auc_vs_xgb.mean()),
        'delta_auc_oof_vs_90_10': overall['roc_auc'] - reference['roc_auc'],
        'delta_log_loss_vs_90_10': overall['log_loss'] - reference['log_loss'],
        'delta_brier_vs_90_10': overall['brier_score'] - reference['brier_score'],
        'folds_mejora_vs_90_10': int(table.delta_roc_auc_vs_90_10.gt(0).sum()),
        'delta_auc_fold_std_vs_90_10': float(table.delta_roc_auc_vs_90_10.std(ddof=1))}
    return summary, fold_records


def plot_results(out, summary, fold_metrics, segments, selection, regions):
    folder = out / 'graficos'
    folder.mkdir()
    ordered = summary.sort_values('peso_mlp')
    best, recommended = selection['best_weight_percent']/100, selection['recommended_weight_percent']/100
    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(folder / filename, dpi=140, bbox_inches='tight')
        plt.close(fig)
    def references(ax):
        ax.axvline(.1, color='gray', linestyle='--', label='Baseline 90/10')
        ax.axvline(best, color='red', linestyle=':', label='Máximo observado')
        if best != recommended:
            ax.axvline(recommended, color='green', linestyle='-.', label='Candidata estable')
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(ordered.peso_mlp, ordered.auc_cv_media, marker='.', label='AUC CV medio')
    coarse = ordered.loc[ordered.etapa.eq('gruesa')]
    ax.scatter(coarse.peso_mlp, coarse.auc_cv_media, s=25, label='21 puntos gruesos')
    for weight, label in [(0, 'XGBP_06 individual'), (1, 'MLP_S individual')]:
        value = ordered.loc[ordered.peso_mlp.eq(weight), 'auc_cv_media'].iloc[0]
        ax.scatter([weight], [value], marker='s')
        ax.annotate(label, (weight, value), xytext=(6 if weight == 0 else -105, 10), textcoords='offset points')
    references(ax)
    for left, right in regions:
        ax.axvspan(left/100, right/100, color='orange', alpha=.08)
    ax.set(xlabel='Peso de MLP_S (w)', ylabel='ROC AUC CV medio', xlim=(-.02, 1.02),
           title='Espacio completo de ponderaciones; desarrollo reutilizado')
    ax.legend(fontsize=8)
    finish(fig, '01_auc_intervalo_completo.png')
    fig, axes = plt.subplots(1, len(regions), figsize=(max(8, 7*len(regions)), 4), squeeze=False)
    for ax, (left, right) in zip(axes.ravel(), regions):
        chosen = ordered.loc[ordered.weight_percent.between(left, right)]
        ax.plot(chosen.peso_mlp, chosen.auc_cv_media, marker='o', label='AUC medio')
        ax.axhline(ordered.auc_cv_media.max()-CONFIG['competitive_mean_auc_tolerance'], color='purple',
                   linestyle=':', label='Máximo − tolerancia descriptiva')
        references(ax)
        ax.set(xlabel='Peso de MLP_S', ylabel='ROC AUC CV medio', title=f'Refinamiento [{left/100:.2f}, {right/100:.2f}]')
        ax.legend(fontsize=7)
    finish(fig, '02_zoom_regiones.png')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for fold, group in fold_metrics.groupby('fold'):
        group = group.sort_values('peso_mlp')
        for ax in axes:
            ax.plot(group.peso_mlp, group.roc_auc, marker='.', label=f'Fold {fold}')
    for ax in axes:
        references(ax)
        ax.set(xlabel='Peso MLP_S', ylabel='ROC AUC externo')
    axes[0].set(title='Cinco curvas, intervalo completo')
    axes[1].set(xlim=(min(x[0] for x in regions)/100, max(x[1] for x in regions)/100), title='Detalle de zonas refinadas')
    axes[0].legend(fontsize=7)
    finish(fig, '03_auc_por_fold.png')
    for metric, filename, title in [('log_loss_oof', '04_log_loss.png', 'Log loss OOF: menor es mejor'),
                                     ('brier_oof', '05_brier.png', 'Brier OOF: menor es mejor')]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax in axes:
            ax.plot(ordered.peso_mlp, ordered[metric], marker='.')
            references(ax)
            ax.set(xlabel='Peso MLP_S', ylabel=metric, title=title)
        axes[1].set_xlim(min(x[0] for x in regions)/100, max(x[1] for x in regions)/100)
        axes[0].legend(fontsize=7)
        finish(fig, filename)
    fig, ax = plt.subplots(figsize=(12, 8))
    pivot = segments.loc[segments.segmento.ne('General')].pivot(index='segmento', columns='peso_mlp', values='delta_auc_vs_90_10')
    limit = max(float(np.abs(pivot.to_numpy()).max()), 1e-8)
    image = ax.imshow(pivot.to_numpy(), cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks(range(len(pivot.columns)), [f'{w:.2f}' for w in pivot.columns])
    ax.set_yticks(range(len(pivot)), pivot.index)
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f'{pivot.iloc[i,j]:+.5f}', ha='center', va='center', fontsize=7)
    ax.set(xlabel='Peso global de MLP_S', title='Finalistas y referencias: delta AUC por población frente a 90/10')
    fig.colorbar(image, ax=ax, label='Delta AUC OOF dentro del grupo')
    finish(fig, '06_finalistas_por_segmento.png')


def run_experiment():
    start = perf_counter()
    run_id = datetime.now(timezone.utc).strftime('PESOS_MLPS_%Y%m%d_%H%M%S_%f')
    out = PHASE / '00_resultados' / run_id
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'configuracion.json', CONFIG)
    data, sources = read_frozen()
    coarse_summaries, records = [], []
    for percent in range(0, 101, 5):
        summary, folds = evaluate_weight(data, percent, 'gruesa')
        coarse_summaries.append(summary)
        records.extend(folds)
    coarse = pd.DataFrame(coarse_summaries)
    assert len(coarse) == 21
    coarse.to_csv(out / 'metricas_busqueda_gruesa.csv', index=False)
    regions, reasons = refinement_regions(coarse)
    summaries = list(coarse_summaries)
    already = set(coarse.weight_percent)
    fine_weights = sorted({i for left, right in regions for i in range(left, right+1)} - already)
    print('Regiones a refinar:', regions, '| configuraciones finas nuevas:', len(fine_weights), flush=True)
    for percent in fine_weights:
        summary, folds = evaluate_weight(data, percent, 'fina')
        summaries.append(summary)
        records.extend(folds)
    summary, folds = pd.DataFrame(summaries), pd.DataFrame(records)
    summary = summary.sort_values('weight_percent').reset_index(drop=True)
    assert not summary.weight_percent.duplicated().any()
    pivot = folds.pivot(index='weight_percent', columns='fold', values='roc_auc')
    regret = pivot.max(axis=0) - pivot
    summary['max_fold_regret'] = summary.weight_percent.map(regret.max(axis=1))
    summary['mean_fold_regret'] = summary.weight_percent.map(regret.mean(axis=1))
    summary['delta_vs_max_auc'] = summary.auc_cv_media - summary.auc_cv_media.max()
    summary['near_best_mean'] = summary.delta_vs_max_auc.ge(-CONFIG['competitive_mean_auc_tolerance'])
    summary['within_fold_tolerance'] = summary.max_fold_regret.le(CONFIG['competitive_max_fold_regret'])
    summary['competitive_consistently'] = summary.near_best_mean & summary.within_fold_tolerance
    best = summary.sort_values(['auc_cv_media','log_loss_oof','weight_percent'], ascending=[False,True,True]).iloc[0]
    pool = summary.loc[summary.competitive_consistently]
    fallback = pool.empty
    if fallback:
        pool = summary.loc[summary.near_best_mean]
        recommended = pool.sort_values(['max_fold_regret','log_loss_oof','weight_percent']).iloc[0]
    else:
        recommended = pool.sort_values(['log_loss_oof','weight_percent']).iloc[0]
    best_percent, recommended_percent = int(best.weight_percent), int(recommended.weight_percent)
    selection = {'best_weight_percent': best_percent, 'recommended_weight_percent': recommended_percent,
        'recommendation_fallback_used': fallback,
        'competitive_weights_percent': summary.loc[summary.competitive_consistently, 'weight_percent'].astype(int).tolist(),
        'near_best_mean_weights_percent': summary.loc[summary.near_best_mean,'weight_percent'].astype(int).tolist(),
        'rule': CONFIG['recommendation'], 'independent_generalization_estimate': False}
    fold_optima = []
    for fold, group in folds.groupby('fold'):
        optimum = group.sort_values(['roc_auc','log_loss','weight_percent'], ascending=[False,True,True]).iloc[0]
        for_percent = group.set_index('weight_percent')
        fold_optima.append({'fold': int(fold), 'best_weight_percent': int(optimum.weight_percent),
            'best_auc': float(optimum.roc_auc), 'recommended_auc': float(for_percent.loc[recommended_percent,'roc_auc']),
            'recommended_regret': float(optimum.roc_auc - for_percent.loc[recommended_percent,'roc_auc']),
            'global_max_regret': float(optimum.roc_auc - for_percent.loc[best_percent,'roc_auc'])})
    summary.to_csv(out / 'comparacion_general.csv', index=False)
    folds.to_csv(out / 'metricas_por_fold.csv', index=False)
    folds[['modelo','peso_mlp','fold','delta_roc_auc_vs_90_10','delta_log_loss_vs_90_10','delta_brier_score_vs_90_10']].to_csv(
        out / 'diferencias_pareadas_vs_90_10.csv', index=False)
    pd.DataFrame(fold_optima).to_csv(out / 'metricas_optimos_por_fold.csv', index=False)
    summary.loc[summary.weight_percent.between(best_percent-2,best_percent+2)].to_csv(out / 'metricas_sensibilidad_local.csv', index=False)
    ordered = summary.sort_values(['auc_cv_media','log_loss_oof','weight_percent'], ascending=[False,True,True])
    ordered.head(10).to_csv(out / 'metricas_top_10.csv', index=False)
    min_loss = int(summary.loc[summary.log_loss_oof.idxmin(),'weight_percent'])
    min_brier = int(summary.loc[summary.brier_oof.idxmin(),'weight_percent'])
    finalists = sorted({0, 10, 20, 100, best_percent, recommended_percent, min_loss, min_brier})
    exported = data[['row_index','ID','RECARGA','EDAD','ANTIG','fold']].copy()
    for percent in finalists:
        w = percent/100
        exported[name(percent)] = (1-w)*data.XGBP_06 + w*data.MLP_S
    exported.to_csv(out / 'predicciones_oof_finalistas.csv', index=False, float_format='%.17g')
    groups = masks(data)
    segment_records, segment_folds, decompositions = [], [], []
    for percent in finalists:
        p = exported[name(percent)].to_numpy()
        diagnostic = data[['RECARGA','EDAD','ANTIG','fold']].copy()
        diagnostic['probabilidad'] = p
        for label, mask in groups.items():
            record = metricas_segmento(diagnostic.loc[mask], label)
            base = simple_metrics(data.RECARGA.to_numpy()[mask], exported[name(10)].to_numpy()[mask])
            record.update(modelo=name(percent), peso_mlp=percent/100,
                delta_auc_vs_90_10=record['roc_auc']-base['roc_auc'],
                delta_log_loss_vs_90_10=record['log_loss']-base['log_loss'],
                delta_brier_vs_90_10=record['brier_score']-base['brier_score'])
            segment_records.append(record)
            for fold in range(1, 6):
                chosen = mask & data.fold.eq(fold).to_numpy()
                m = simple_metrics(data.RECARGA.to_numpy()[chosen], p[chosen])
                b = simple_metrics(data.RECARGA.to_numpy()[chosen], exported[name(10)].to_numpy()[chosen])
                segment_folds.append({'modelo':name(percent),'peso_mlp':percent/100,'segmento':label,'fold':fold,
                    'n':int(chosen.sum()),**m,'delta_auc_vs_90_10':m['roc_auc']-b['roc_auc']})
        decomp = calcular_informes(diagnostic)['descomposicion_auc']
        decomp['modelo'], decomp['peso_mlp'] = name(percent), percent/100
        decompositions.append(decomp)
    segments = pd.DataFrame(segment_records)
    segments.to_csv(out / 'metricas_por_segmento.csv', index=False)
    pd.DataFrame(segment_folds).to_csv(out / 'metricas_segmentos_por_fold.csv', index=False)
    pd.concat(decompositions, ignore_index=True).to_csv(out / 'metricas_descomposicion_auc.csv', index=False)
    bootstrap_tables, interval_records = [], []
    for percent in sorted({best_percent, recommended_percent}):
        label = name(percent)
        replicas = bootstrap_primary(exported, label, name(10))
        replicas['modelo'], replicas['peso_mlp'] = label, percent/100
        bootstrap_tables.append(replicas)
        point = summary.loc[summary.weight_percent.eq(percent)].iloc[0]
        for metric, field in [('delta_auc_cv_media','delta_auc_cv_vs_90_10'),
                              ('delta_log_loss_oof','delta_log_loss_vs_90_10'), ('delta_brier_oof','delta_brier_vs_90_10')]:
            interval_records.append({'modelo':label,'peso_mlp':percent/100,'metrica':metric,'estimacion':float(point[field]),
                'limite_inferior':float(replicas[metric].quantile(.025)),
                'limite_superior':float(replicas[metric].quantile(.975)), 'replicas':len(replicas),
                'sesgo_seleccion_corregido':False,'incertidumbre_entrenamiento_incluida':False})
    pd.concat(bootstrap_tables, ignore_index=True).to_csv(out / 'bootstrap_replicas.csv', index=False)
    pd.DataFrame(interval_records).to_csv(out / 'metricas_intervalos_bootstrap.csv', index=False)
    plot_results(out, summary, folds, segments, selection, regions)
    assert all(digest(ROOT / p) == h for p,h in sources.items())
    manifest = {'run_id':run_id,'created_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(data),
        'sources':sources,'selection':selection,'fine_regions_percent':regions,'fine_region_reasons':reasons,
        'coarse_count':21,'additional_fine_count':len(fine_weights),'total_weight_count':len(summary),
        'finalist_weights_percent':finalists,'min_log_loss_weight_percent':min_loss,'min_brier_weight_percent':min_brier,
        'new_model_fit_count':0,'weight_selection_on_reused_oof':True,'holdout_used':False,'kaggle_test_used':False,
        'submission_performed':False,'bootstrap_conditional':True,'bootstrap_corrects_selection_bias':False,
        'seconds_total':perf_counter()-start,
        'code_hashes':{relative(p):digest(p) for p in [Path(__file__), PHASE/'soporte/aporte_mlp_s.py',
             PHASE/'soporte/analisis_mlp.py',PHASE/'soporte/benchmark_mlp.py',ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']},
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}}
    save_json(out / 'manifiesto.json', manifest)
    verify(out)
    print('RESULTADOS:', out, flush=True)
    print('SELECCIÓN EXPLORATORIA:', selection, flush=True)
    return out


def verify(out):
    out = Path(out)
    config = load_json(out/'configuracion.json')
    assert config == CONFIG
    manifest = load_json(out/'manifiesto.json')
    for paths, base in [(manifest['sources'], ROOT), (manifest['code_hashes'], ROOT), (manifest['artifact_hashes'], out)]:
        for p,h in paths.items():
            assert digest(base/p)==h,p
    original,_ = read_frozen()
    saved = pd.read_csv(out/'predicciones_oof_finalistas.csv',float_precision='round_trip')
    for col in ['row_index','ID','RECARGA','EDAD','ANTIG','fold']:
        np.testing.assert_array_equal(saved[col],original[col])
    summary = pd.read_csv(out/'comparacion_general.csv')
    folds = pd.read_csv(out/'metricas_por_fold.csv')
    assert len(summary)==manifest['total_weight_count'] and len(folds)==5*len(summary)
    coarse = summary.loc[summary.etapa.eq('gruesa')]
    assert len(coarse)==21 and set(coarse.weight_percent)==set(range(0,101,5))
    regions,_=refinement_regions(coarse)
    assert regions==manifest['fine_regions_percent']
    expected_weights=set(range(0,101,5))|{x for l,r in regions for x in range(l,r+1)}
    assert set(summary.weight_percent)==expected_weights
    # Audita todos los puntos de la rejilla, no solo los finalistas.
    for row in summary.itertuples():
        computed, parts=evaluate_weight(original,int(row.weight_percent),row.etapa)
        for metric in ['auc_cv_media','auc_cv_std','auc_oof','log_loss_oof','brier_oof','delta_auc_cv_vs_90_10']:
            assert np.isclose(computed[metric],getattr(row,metric),atol=1e-12,rtol=0),(row.weight_percent,metric)
        registered=folds.loc[folds.weight_percent.eq(row.weight_percent)].sort_values('fold')
        np.testing.assert_allclose(registered.roc_auc,[part['roc_auc'] for part in parts],atol=1e-12,rtol=0)
    for percent in manifest['finalist_weights_percent']:
        w=percent/100
        np.testing.assert_array_equal(saved[name(percent)],(1-w)*original.XGBP_06+w*original.MLP_S)
    previous=ROOT/'08_Benchmark_MLP/00_resultados/APORTE_MLPS_20261130_032221_820985/comparacion_general.csv'
    prior=pd.read_csv(previous).set_index('modelo')
    for percent,label in [(0,'XGBP_06'),(10,'XGBP_06_MLP_S_10pct'),(20,'XGBP_06_MLP_S_20pct'),(100,'MLP_S')]:
        row=summary.loc[summary.weight_percent.eq(percent)].iloc[0]
        assert np.isclose(row.auc_cv_media,prior.loc[label,'auc_cv_media'],atol=1e-12,rtol=0)
    return {'status':'passed','rows':len(saved),'weights_checked':len(summary),'coarse_weights':21,
        'original_oof_and_folds_unchanged':True,'historical_0_10_20_100_percent_reproduced':True,
        'new_model_fits':0,'holdout_or_kaggle_used':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ejecutar',action='store_true')
    group.add_argument('--verificar',type=Path,metavar='CARPETA')
    args=parser.parse_args()
    if args.ejecutar:run_experiment()
    else:print(verify(args.verificar))
