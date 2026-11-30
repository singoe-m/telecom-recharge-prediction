"""Experimento acotado de mezclas fijas con MLP_S; sin ajustar modelos o pesos."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import sys
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss, roc_auc_score

from benchmark_mlp import ROOT, PHASE, digest, load_json, save_json, relative, document_run
from analisis_mlp import masks, individual_loss
sys.path.insert(0, str(ROOT / '05_Evaluacion_errores_SUB_001'))
from metricas_oof import metricas_segmento

PARENT_ID = 'MLP_20261130_025939_587466'
FROZEN_HASHES = {
    'predicciones_oof.csv': 'feb7badd2059f5fc371b970e54b9769de3992e2506be6d8c39d87410e64ddc84',
    'comparacion_general.csv': 'f0ca39315a06a8a4bf97612f21f6addb6f4b9cd0dacc284d2edf090a8abe76e4',
    'metricas_por_fold.csv': '90e92c07078fd4488d4e362992b6d2f9d4d54ed39847fe7f808fbfab5e955a3c',
}
CONFIG = {
    'parent_run': PARENT_ID,
    'boosters': ['XGBP_06', 'CAT_07', 'LGB_06'],
    'mlp': 'MLP_S', 'mlp_weights': [0.05, 0.10, 0.20],
    'formula': '(1 - peso_mlp) * p_booster + peso_mlp * p_MLP_S',
    'primary_baseline': 'XGBP_06', 'primary_candidate': 'XGBP_06_MLP_S_10pct',
    'primary_metric': 'mean of five external fold ROC AUC differences',
    'weight_fitting': False, 'weight_selection': False,
    'bootstrap': {'replicates': 1000, 'seed': 31042,
                  'strata': ['external_fold', 'RECARGA'], 'paired': True,
                  'interval': 'percentile 2.5%, 97.5%, conditional on frozen scores'},
}


def specifications():
    specs = [{'modelo': t, 'referencia': t, 'peso_mlp': 0.0, 'tipo': 'booster'} for t in CONFIG['boosters']]
    specs += [{'modelo': 'MLP_S', 'referencia': 'MLP_S', 'peso_mlp': 1.0, 'tipo': 'contexto'}]
    specs += [{'modelo': f'{t}_MLP_S_{int(w*100):02d}pct', 'referencia': t, 'peso_mlp': w, 'tipo': 'mezcla_fija'}
              for t in CONFIG['boosters'] for w in CONFIG['mlp_weights']]
    assert len(specs) == 13
    return specs


def read_frozen():
    parent = PHASE / '00_resultados' / PARENT_ID
    sources = {}
    for filename, expected in FROZEN_HASHES.items():
        p = parent / filename
        assert digest(p) == expected, filename
        sources[relative(p)] = digest(p)
    data = pd.read_csv(parent / 'predicciones_oof.csv', float_precision='round_trip')
    assert len(data) == 117043 and data.ID.is_unique
    np.testing.assert_array_equal(data.row_index, np.arange(len(data)))
    assert set(data.fold) == {1, 2, 3, 4, 5} and set(data.RECARGA) == {0, 1}
    # Contraste con las asignaciones históricas; no se abre ningún dataset reservado.
    historical = ROOT / '05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv'
    prov_path = historical.parent / 'oof_procedencia.json'
    prov = load_json(prov_path)
    assert digest(historical) == prov['predictions_sha256']
    original = pd.read_csv(historical, usecols=['ID', 'RECARGA', 'fold'])
    for col in ['ID', 'RECARGA', 'fold']:
        np.testing.assert_array_equal(data[col], original[col])
    sources[relative(historical)] = digest(historical)
    sources[relative(prov_path)] = digest(prov_path)
    for name in [*CONFIG['boosters'], 'MLP_S']:
        assert np.isfinite(data[name]).all() and data[name].between(0, 1).all()
    return data, sources


def simple_metrics(y, p):
    return {'roc_auc': float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan,
            'log_loss': float(log_loss(y, p, labels=[0, 1])) if len(y) else np.nan,
            'brier_score': float(np.mean((p - y) ** 2)) if len(y) else np.nan}


def score_spec(y, p):
    _, inverse = np.unique(p, return_inverse=True)
    return {'positive': np.flatnonzero(y == 1), 'negative': np.flatnonzero(y == 0),
            'inverse': inverse, 'groups': int(inverse.max()) + 1}


def weighted_auc(spec, counts):
    pos, neg, inverse, n = spec['positive'], spec['negative'], spec['inverse'], spec['groups']
    wp = np.bincount(inverse[pos], weights=counts[pos], minlength=n)
    wn = np.bincount(inverse[neg], weights=counts[neg], minlength=n)
    return float(np.sum(wp * (np.cumsum(wn) - 0.5 * wn)) / (wp.sum() * wn.sum()))


def bootstrap_primary(data, candidate, baseline):
    config = CONFIG['bootstrap']
    rng = np.random.default_rng(config['seed'])
    prepared = []
    for fold, frame in data.groupby('fold', sort=True):
        y = frame.RECARGA.to_numpy()
        a, b = frame[candidate].to_numpy(), frame[baseline].to_numpy()
        sa, sb = score_spec(y, a), score_spec(y, b)
        ones = np.ones(len(y), dtype=int)
        assert np.isclose(weighted_auc(sa, ones), roc_auc_score(y, a), atol=1e-12, rtol=0)
        assert np.isclose(weighted_auc(sb, ones), roc_auc_score(y, b), atol=1e-12, rtol=0)
        prepared.append((y, a, b, sa, sb, individual_loss(y, a) - individual_loss(y, b),
                         (a - y)**2 - (b - y)**2))
    records = []
    for replicate in range(config['replicates']):
        aucs, loss_sum, brier_sum, total = [], 0.0, 0.0, 0
        for j, (y, a, b, sa, sb, losses, briers) in enumerate(prepared):
            pos, neg = sa['positive'], sa['negative']
            sampled = np.concatenate([rng.choice(pos, size=len(pos), replace=True),
                                      rng.choice(neg, size=len(neg), replace=True)])
            counts = np.bincount(sampled, minlength=len(y))
            # Auditoría del cálculo rápido contra sklearn con recuentos como sample_weight.
            if replicate == 0:
                for p, spec in [(a, sa), (b, sb)]:
                    assert np.isclose(weighted_auc(spec, counts), roc_auc_score(y, p, sample_weight=counts), atol=1e-12, rtol=0)
            aucs.append(weighted_auc(sa, counts) - weighted_auc(sb, counts))
            loss_sum += float(np.sum(counts * losses))
            brier_sum += float(np.sum(counts * briers))
            total += len(y)
        records.append({'replica': replicate + 1, 'delta_auc_cv_media': float(np.mean(aucs)),
                        'delta_log_loss_oof': loss_sum / total, 'delta_brier_oof': brier_sum / total})
        if (replicate + 1) % 250 == 0:
            print(f'Bootstrap principal: {replicate+1}/{config["replicates"]}', flush=True)
    return pd.DataFrame(records)


def plot_results(out, data, summary, fold_metrics, segments, intervals):
    directory = out / 'graficos'
    directory.mkdir()
    specs = specifications()
    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=140, bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for tree in CONFIG['boosters']:
        rows = summary.loc[summary.referencia.eq(tree)].sort_values('peso_mlp')
        for ax, metric in zip(axes, ['delta_auc_cv_media', 'delta_log_loss_oof', 'delta_brier_oof']):
            ax.plot(rows.peso_mlp * 100, rows[metric], marker='o', label=tree)
            ax.axhline(0, color='gray', linewidth=.7)
            ax.set(xlabel='% MLP_S, peso fijo', ylabel=metric)
            ax.set_xticks([0, 5, 10, 20])
            ax.legend(fontsize=8)
    fig.suptitle('Sensibilidad predefinida; AUC positivo favorece mezcla, pérdidas negativas favorecen mezcla', fontsize=10)
    finish(fig, '01_sensibilidad_pesos.png')
    primary = CONFIG['primary_candidate']
    subset = fold_metrics.loc[fold_metrics.modelo.eq(primary)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ['delta_roc_auc', 'delta_log_loss', 'delta_brier_score']):
        ax.bar(subset.fold, subset[metric])
        ax.axhline(0, color='gray', linewidth=1)
        ax.set(xlabel='Fold externo', ylabel=metric, xticks=range(1, 6))
    fig.suptitle('Comparación principal: 90 % XGBP_06 + 10 % MLP_S frente a XGBP_06')
    finish(fig, '02_principal_por_fold.png')
    names = [s['modelo'] for s in specs if s['tipo'] == 'mezcla_fija' and s['peso_mlp'] == .1]
    pivot = segments.loc[segments.modelo.isin(names) & segments.segmento.ne('General')].pivot(
        index='segmento', columns='modelo', values='delta_roc_auc')
    fig, ax = plt.subplots(figsize=(10, 7))
    maximum = float(np.abs(pivot.to_numpy()).max())
    im = ax.imshow(pivot, cmap='RdBu', vmin=-maximum, vmax=maximum, aspect='auto')
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=20, ha='right')
    ax.set_yticks(range(len(pivot)), pivot.index)
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f'{pivot.iloc[i,j]:+.5f}', ha='center', va='center', fontsize=8)
    ax.set_title('Cambio de AUC dentro de poblaciones, 10 % MLP_S frente a su booster')
    fig.colorbar(im, ax=ax, label='Delta AUC OOF agrupado')
    finish(fig, '03_aporte_por_poblacion.png')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name in ['XGBP_06', 'MLP_S', primary]:
        freq, probability = calibration_curve(data.RECARGA, data[name], n_bins=10, strategy='quantile')
        axes[0].plot(probability, freq, marker='.', label=name)
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[0].set(xlabel='Probabilidad media por decil', ylabel='Frecuencia observada', title='Calibración descriptiva')
    axes[0].legend(fontsize=8)
    bootstrap = pd.read_csv(out / 'bootstrap_replicas.csv')
    axes[1].hist(bootstrap.delta_auc_cv_media, bins=35)
    axes[1].axvline(0, color='black', linestyle='--', label='Sin cambio')
    for limit in ['limite_inferior', 'limite_superior']:
        value = intervals.loc[intervals.metrica.eq('delta_auc_cv_media'), limit].iloc[0]
        axes[1].axvline(value, color='red', linestyle=':')
    axes[1].set(xlabel='Delta AUC medio en réplica', ylabel='Frecuencia', title='Bootstrap condicional a OOF congeladas')
    axes[1].legend(fontsize=8)
    finish(fig, '04_calibracion_y_bootstrap.png')


def run_experiment():
    start = perf_counter()
    protocol = PHASE / 'README.md'
    assert protocol.is_file()
    run_id = datetime.now(timezone.utc).strftime('APORTE_MLPS_%Y%m%d_%H%M%S_%f')
    out = PHASE / '00_resultados' / run_id
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / 'configuracion.json', CONFIG)
    original, sources = read_frozen()
    data = original[['row_index', 'ID', 'RECARGA', 'EDAD', 'ANTIG', 'fold', *CONFIG['boosters'], 'MLP_S']].copy()
    specs = specifications()
    for spec in specs:
        if spec['tipo'] == 'mezcla_fija':
            w = spec['peso_mlp']
            data[spec['modelo']] = (1-w) * data[spec['referencia']] + w * data.MLP_S
    groups = masks(data)
    fold_records, segment_records = [], []
    y = data.RECARGA.to_numpy()
    for spec in specs:
        name, baseline = spec['modelo'], spec['referencia']
        p, b = data[name].to_numpy(), data[baseline].to_numpy()
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        for fold in range(1, 6):
            selected = data.fold.eq(fold).to_numpy()
            current, reference = simple_metrics(y[selected], p[selected]), simple_metrics(y[selected], b[selected])
            fold_records.append({**spec, 'fold': fold, 'n': int(selected.sum()), **current,
                                 **{f'delta_{k}': current[k] - reference[k] for k in current}})
        for label, selected in groups.items():
            df = data.loc[selected, ['RECARGA']].copy()
            df['probabilidad'] = p[selected]
            record = metricas_segmento(df, label)
            reference = simple_metrics(y[selected], b[selected])
            segment_records.append({**spec, **record,
                **{f'delta_{k}': record[k] - reference[k] for k in reference}})
    folds, segments = pd.DataFrame(fold_records), pd.DataFrame(segment_records)
    summary = folds.groupby(['modelo', 'referencia', 'peso_mlp', 'tipo'], sort=False).agg(
        auc_cv_media=('roc_auc', 'mean'), auc_cv_std=('roc_auc', 'std'),
        auc_cv_min=('roc_auc', 'min'), auc_cv_max=('roc_auc', 'max'),
        log_loss_media=('log_loss', 'mean'), brier_media=('brier_score', 'mean'),
        delta_auc_cv_media=('delta_roc_auc', 'mean'), delta_auc_cv_std=('delta_roc_auc', 'std'),
        folds_mejora_auc=('delta_roc_auc', lambda x: int(x.gt(0).sum()))).reset_index()
    for row in summary.itertuples():
        selected = summary.modelo.eq(row.modelo)
        current, baseline = simple_metrics(y, data[row.modelo].to_numpy()), simple_metrics(y, data[row.referencia].to_numpy())
        for k, v in [('auc_oof', current['roc_auc']), ('log_loss_oof', current['log_loss']), ('brier_oof', current['brier_score']),
                     ('delta_auc_oof', current['roc_auc'] - baseline['roc_auc']),
                     ('delta_log_loss_oof', current['log_loss'] - baseline['log_loss']),
                     ('delta_brier_oof', current['brier_score'] - baseline['brier_score'])]:
            summary.loc[selected, k] = v
    folds.to_csv(out / 'metricas_por_fold.csv', index=False)
    summary.to_csv(out / 'comparacion_general.csv', index=False)
    segments.to_csv(out / 'metricas_por_segmento.csv', index=False)
    data.to_csv(out / 'predicciones_oof.csv', index=False, float_format='%.17g')
    replicas = bootstrap_primary(data, CONFIG['primary_candidate'], CONFIG['primary_baseline'])
    replicas.to_csv(out / 'bootstrap_replicas.csv', index=False)
    primary = summary.loc[summary.modelo.eq(CONFIG['primary_candidate'])].iloc[0]
    intervals = pd.DataFrame([{'metrica': metric, 'estimacion': primary[metric],
        'limite_inferior': float(replicas[metric].quantile(.025)),
        'limite_superior': float(replicas[metric].quantile(.975)),
        'replicas': CONFIG['bootstrap']['replicates'],
        'alcance': 'condicional a probabilidades OOF congeladas; no incertidumbre total de entrenamiento/selección'}
        for metric in ['delta_auc_cv_media', 'delta_log_loss_oof', 'delta_brier_oof']])
    intervals.to_csv(out / 'metricas_intervalos_bootstrap.csv', index=False)
    plot_results(out, data, summary, folds, segments, intervals)
    assert all(digest(ROOT / p) == h for p, h in sources.items())
    document_run(out, {'completed_at_utc': datetime.now(timezone.utc).isoformat(),
                'parent_run': PARENT_ID, 'rows': len(data),
                'sources': sources,
                'new_model_fit_count': 0, 'weight_fit_count': 0, 'weight_selection': False,
                'fixed_blend_count': 9, 'holdout_used': False, 'kaggle_test_used': False,
                'independent_validation': False, 'nested_cv': False, 'submission_performed': False,
                'seconds_total': perf_counter() - start})
    verify(out)
    print(summary[['modelo', 'auc_cv_media', 'delta_auc_cv_media', 'folds_mejora_auc', 'log_loss_oof', 'brier_oof']].to_string(index=False), flush=True)
    print(intervals.to_string(index=False), flush=True)
    print('RESULTADOS:', out, flush=True)
    return out


def verify(out):
    out = Path(out)
    assert load_json(out / 'configuracion.json') == CONFIG
    original, _ = read_frozen()
    data = pd.read_csv(out / 'predicciones_oof.csv', float_precision='round_trip')
    for col in ['row_index', 'ID', 'RECARGA', 'EDAD', 'ANTIG', 'fold', *CONFIG['boosters'], 'MLP_S']:
        np.testing.assert_array_equal(data[col], original[col])
    summary = pd.read_csv(out / 'comparacion_general.csv').set_index('modelo')
    folds = pd.read_csv(out / 'metricas_por_fold.csv')
    assert len(folds) == 65 and not folds.duplicated(['modelo', 'fold']).any()
    for spec in specifications():
        name, base = spec['modelo'], spec['referencia']
        if spec['tipo'] == 'mezcla_fija':
            expected = (1 - spec['peso_mlp']) * original[base] + spec['peso_mlp'] * original.MLP_S
            np.testing.assert_array_equal(data[name], expected)
        for fold in range(1, 6):
            selected = data.fold.eq(fold)
            record = folds.loc[folds.modelo.eq(name) & folds.fold.eq(fold)].iloc[0]
            assert np.isclose(roc_auc_score(data.RECARGA[selected], data.loc[selected, name]), record.roc_auc, atol=1e-12, rtol=0)
        assert np.isclose(log_loss(data.RECARGA, data[name], labels=[0, 1]), summary.loc[name, 'log_loss_oof'], atol=1e-12, rtol=0)
    replicas = pd.read_csv(out / 'bootstrap_replicas.csv')
    assert len(replicas) == 1000 and np.isfinite(replicas.to_numpy()).all()
    intervals = pd.read_csv(out / 'metricas_intervalos_bootstrap.csv')
    for record in intervals.itertuples():
        np.testing.assert_allclose([record.limite_inferior, record.limite_superior],
                                   replicas[record.metrica].quantile([.025, .975]), atol=1e-12, rtol=0)
    report = {'status': 'passed', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'rows': len(data), 'fixed_blends': 9, 'fold_metrics': 65,
              'original_folds_and_base_oof_unchanged': True, 'blend_formula_exact': True,
              'bootstrap_weighted_auc_checked_against_sklearn': True,
              'new_model_fits': 0, 'weight_fits': 0, 'holdout_or_kaggle_test_opened': False}
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ejecutar', action='store_true')
    parser.add_argument('--verificar', action='store_true')
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.ejecutar:
        run_experiment()
    elif args.verificar:
        out = args.run or PHASE / '00_resultados/APORTE_MLPS_20261130_032221_820985'
        print(verify(out))
    else:
        parser.error('Indicar --ejecutar o --verificar; no hay experimentos implícitos.')
