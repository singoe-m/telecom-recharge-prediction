"""Blending FE desde OOF congeladas. Sin estimadores, entrenamiento o datos reservados."""
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd

from diagnostico_features import ROOT, PHASE, populations, digest, save_json
sys.path.insert(0, str(ROOT / '05_Evaluacion_errores_SUB_001'))
from metricas_oof import metricas_segmento, descomponer_auc

PARENT = PHASE / '00_resultados/FE_SCREEN_20261130_185545_376826'
BOOSTERS = ['XGBP_06_F04', 'XGBP_06_F06', 'CAT_07_F04', 'CAT_07_F06', 'LGB_06_F04', 'LGB_06_F06']
NEURONS = ['MLP_S_F06', 'MLP_S_F07', 'MLP_S_F07_replace']
GLOBAL = 'ENS_ORIGINAL_XGBP_06'
PRIMARY = 'ENS_CAT_07_F06'
CONFIG = {'parent_run': PARENT.name, 'boosters': BOOSTERS, 'neurons': NEURONS,
          'weights': {'booster': .85, 'MLP': .15}, 'candidate_count': 18,
          'primary_reference': PRIMARY, 'global_reference': GLOBAL,
          'interaction_practical_tolerance': .00001,
          'interaction_metric': 'mean fold AUC; four corners, same original booster and fixed weights',
          'featured_rule': 'top 3 candidate AUC CV + best candidate for each original booster algorithm',
          'ranking_rule': 'max AUC CV; exact ties: min OOF log loss, min Brier, ID',
          'new_model_fit_count': 0, 'weight_optimization': False, 'new_feature_combinations': False}


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_code_hashes():
    files = [Path(__file__), PHASE/'soporte/diagnostico_features.py',
             ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def notebook_hash():
    nb = load_json(PHASE/'notebooks/03_blending_componentes_fe.ipynb')
    canonical = json.dumps([(c['cell_type'], c['source']) for c in nb['cells']], ensure_ascii=False)
    return sha256(canonical.encode('utf-8')).hexdigest()


def load_inputs():
    sources = {}
    def checked(path, expected=None):
        actual = digest(path)
        if expected is not None:
            assert actual == expected, f'Fuente modificada: {path}'
        sources[Path(path).relative_to(ROOT).as_posix()] = actual
        return path
    train_manifest = load_json(checked(PARENT/'manifiesto_entrenamiento.json'))
    analysis_manifest = load_json(checked(PARENT/'manifiesto_analisis.json'))
    assert train_manifest['status'] == analysis_manifest['status'] == 'complete'
    assert digest(PARENT/'manifiesto_entrenamiento.json') == analysis_manifest['training_manifest_sha256']
    assert train_manifest['rows'] == 117043 and not train_manifest['holdout_used'] and not train_manifest['kaggle_test_used']
    def parent_csv(name):
        expected = train_manifest['artifact_hashes'].get(name, analysis_manifest['artifact_hashes'].get(name))
        assert expected is not None, name
        return pd.read_csv(checked(PARENT/name, expected), float_precision='round_trip')
    oof = parent_csv('predicciones_oof.csv')
    ensembles = parent_csv('predicciones_ensembles.csv')
    summary = parent_csv('comparacion_general.csv')
    folds = parent_csv('metricas_por_fold.csv')
    parent_config = load_json(checked(PARENT/'configuraciones.json', train_manifest['artifact_hashes']['configuraciones.json']))
    for name in [*BOOSTERS, *NEURONS]:
        spec = parent_config['specs'][name]
        expected_family = name.split('_F')[-1].split('_')[0]
        assert spec['families'] == ['F'+expected_family]
        assert spec['f07_mode'] == ('replace' if name.endswith('_replace') else 'add')
        assert len(spec['features']) == len(set(spec['features'])) and not {'ID','RECARGA'} & set(spec['features'])
    meta = ['row_index', 'ID', 'RECARGA', 'EDAD', 'ANTIG', 'fold']
    assert len(oof) == len(ensembles) == 117043 and oof.ID.is_unique
    np.testing.assert_array_equal(oof.row_index, np.arange(len(oof)))
    for col in meta:
        np.testing.assert_array_equal(oof[col], ensembles[col])
    assert set(oof.RECARGA) == {0, 1} and set(oof.fold) == {1, 2, 3, 4, 5}
    # Solo archivo OOF histórico, nunca train/test/val ni modelos de ningún tipo.
    historical = ROOT/'05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv'
    expected = train_manifest['sources'][historical.relative_to(ROOT).as_posix()]
    old = pd.read_csv(checked(historical, expected), usecols=['ID', 'RECARGA', 'fold'])
    for col in ['ID', 'RECARGA', 'fold']:
        np.testing.assert_array_equal(oof[col], old[col])
    for col in [*BOOSTERS, *NEURONS, 'XGBP_06', 'CAT_07', 'LGB_06', 'MLP_S']:
        assert oof[col].dtype == np.dtype('float64')
        assert np.isfinite(oof[col]).all() and oof[col].between(0, 1).all()
    selected_refs = [GLOBAL, *['ENS_'+b for b in BOOSTERS],
                     *['ENS_ORIGINAL_'+m for m in ['CAT_07', 'LGB_06']], *['ENS_'+n for n in NEURONS]]
    for name in selected_refs:
        p = ensembles[name].to_numpy(dtype=np.float64)
        if name.startswith('ENS_ORIGINAL_'):
            expected_p = .85*oof[name.removeprefix('ENS_ORIGINAL_')].to_numpy()+.15*oof.MLP_S.to_numpy()
        elif name.removeprefix('ENS_') in BOOSTERS:
            expected_p = .85*oof[name.removeprefix('ENS_')].to_numpy()+.15*oof.MLP_S.to_numpy()
        else:
            expected_p = .85*oof.XGBP_06.to_numpy()+.15*oof[name.removeprefix('ENS_')].to_numpy()
        np.testing.assert_allclose(p, expected_p, atol=1e-15, rtol=0)
        row = summary.set_index('id').loc[name]
        fm = folds.loc[folds.id.eq(name)].sort_values('fold')
        assert fm.fold.tolist() == [1, 2, 3, 4, 5]
        assert np.isclose(fm.roc_auc.mean(), row.auc_cv_media, atol=1e-12, rtol=0)
    assert np.isclose(summary.set_index('id').loc[GLOBAL, 'auc_cv_media'], .9189879136863282, atol=1e-12, rtol=0)
    assert np.isclose(summary.set_index('id').loc[PRIMARY, 'auc_cv_media'], .9198231159878, atol=1e-12, rtol=0)
    return oof, ensembles, summary, folds, sources


def score(data, p):
    def one(mask, group):
        result = metricas_segmento(pd.DataFrame({'RECARGA': data.RECARGA.to_numpy()[mask],
                                                'probabilidad': p[mask]}), group)
        return {k: result[k] for k in ['roc_auc', 'log_loss', 'brier_score']}
    overall = one(np.ones(len(data), dtype=bool), 'OOF agrupado')
    folds = [{'fold': f, **one(data.fold.eq(f).to_numpy(), f'Fold {f}')} for f in range(1, 6)]
    auc = np.array([r['roc_auc'] for r in folds])
    return {'auc_cv_media': float(auc.mean()), 'auc_cv_std': float(auc.std(ddof=1)),
            'auc_cv_min': float(auc.min()), 'auc_cv_max': float(auc.max()),
            'auc_oof_agrupado': overall['roc_auc'], 'log_loss_oof': overall['log_loss'],
            'brier_oof': overall['brier_score']}, folds


def run_blending():
    data, frozen, parent_summary, parent_folds, sources = load_inputs()
    out = PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('FE_BLEND_COMPONENTES_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    save_json(out/'configuraciones.json', CONFIG)
    probs, metadata, cache = {}, {}, {}
    def historical(name, role, booster='', neuron='MLP_S'):
        probs[name] = frozen[name].to_numpy(dtype=np.float64)
        metadata[name] = {'rol': role, 'booster': booster, 'neurona': neuron}
        row = parent_summary.set_index('id').loc[name]
        cache[name] = ({k: float(row[k]) for k in ['auc_cv_media', 'auc_cv_std', 'auc_cv_min', 'auc_cv_max',
                       'auc_oof_agrupado', 'log_loss_oof', 'brier_oof']},
                       parent_folds.loc[parent_folds.id.eq(name)].sort_values('fold')[['fold', 'roc_auc', 'log_loss', 'brier_score']].to_dict('records'))
    for model in ['XGBP_06', 'CAT_07', 'LGB_06']:
        historical('ENS_ORIGINAL_'+model, 'referencia_original', model)
    for booster in BOOSTERS:
        historical('ENS_'+booster, 'referencia_booster_fe', booster)
    # Esquinas (original, FE): tres ya existen; seis se calculan solo para el contraste, no son candidatas.
    corner_names = {}
    for model in ['XGBP_06', 'CAT_07', 'LGB_06']:
        for neuron in NEURONS:
            name = 'ENS_'+neuron if model == 'XGBP_06' else f'AUX_{model}__{neuron}'
            corner_names[model, neuron] = name
            if model == 'XGBP_06':
                historical(name, 'auxiliar_interaccion', model, neuron)
            else:
                probs[name] = .85*data[model].to_numpy(dtype=np.float64)+.15*data[neuron].to_numpy(dtype=np.float64)
                metadata[name] = {'rol': 'auxiliar_interaccion', 'booster': model, 'neurona': neuron}
    matrix = .85*data[BOOSTERS].to_numpy(dtype=np.float64)[:, :, None]+.15*data[NEURONS].to_numpy(dtype=np.float64)[:, None, :]
    candidates = []
    for i, booster in enumerate(BOOSTERS):
        for j, neuron in enumerate(NEURONS):
            name = f'BLEND_{booster}__{neuron}'
            candidates.append(name); probs[name] = matrix[:, i, j]
            metadata[name] = {'rol': 'candidata', 'booster': booster, 'neurona': neuron}
    assert len(candidates) == 18 and len(probs) == 36
    for name, p in probs.items():
        assert p.dtype == np.float64 and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        if name not in cache:
            cache[name] = score(data, p)
    rows, per_fold, interactions, interactions_fold = [], [], [], []
    for name, meta in metadata.items():
        own, fs = cache[name]
        local = 'ENS_'+meta['booster'] if meta['booster'] in BOOSTERS else 'ENS_ORIGINAL_'+meta['booster']
        row = {'id': name, **meta, **own, 'referencia_mismo_booster': local}
        for label, ref in [('global', GLOBAL), ('screening', PRIMARY), ('mismo_booster', local)]:
            delta = np.array([a['roc_auc']-b['roc_auc'] for a, b in zip(fs, cache[ref][1])])
            row[f'delta_auc_vs_{label}'] = float(delta.mean())
            row[f'folds_mejora_{label}'] = int((delta > 0).sum())
            row[f'delta_log_loss_vs_{label}'] = own['log_loss_oof']-cache[ref][0]['log_loss_oof']
            row[f'delta_brier_vs_{label}'] = own['brier_oof']-cache[ref][0]['brier_oof']
        rows.append(row)
        for ix, values in enumerate(fs):
            per_fold.append({'id': name, **meta, **values,
                             **{f'delta_auc_vs_{label}': values['roc_auc']-cache[ref][1][ix]['roc_auc']
                                for label, ref in [('global', GLOBAL), ('screening', PRIMARY), ('mismo_booster', local)]}})
        if meta['rol'] == 'candidata':
            model = meta['booster'].rsplit('_F', 1)[0]
            n00 = 'ENS_ORIGINAL_'+model; n10 = 'ENS_'+meta['booster']; n01 = corner_names[model, meta['neurona']]
            values = [cache[name][1][k]['roc_auc']-cache[n10][1][k]['roc_auc']-cache[n01][1][k]['roc_auc']+cache[n00][1][k]['roc_auc'] for k in range(5)]
            mean = float(np.mean(values)); tol = CONFIG['interaction_practical_tolerance']
            interactions.append({'id': name, **meta, 'esquina_00': n00, 'esquina_10': n10, 'esquina_01': n01,
                'auc_00': cache[n00][0]['auc_cv_media'], 'auc_10': cache[n10][0]['auc_cv_media'],
                'auc_01': cache[n01][0]['auc_cv_media'], 'auc_11': own['auc_cv_media'],
                'interaccion_auc_cv': mean, 'interaccion_std_folds': float(np.std(values, ddof=1)),
                'folds_interaccion_positiva': int((np.array(values)>0).sum()),
                'interaccion_auc_oof': own['auc_oof_agrupado']-cache[n10][0]['auc_oof_agrupado']-cache[n01][0]['auc_oof_agrupado']+cache[n00][0]['auc_oof_agrupado'],
                'lectura': 'Superaditiva en AUC' if mean > tol else 'Subaditiva en AUC' if mean < -tol else 'Aproximadamente aditiva (±1e-5)'})
            interactions_fold.extend({'id': name, 'fold': k+1, 'interaccion_auc': v} for k, v in enumerate(values))
    summary = pd.DataFrame(rows); fold_table = pd.DataFrame(per_fold)
    rank = summary.loc[summary.rol.eq('candidata')].sort_values(['auc_cv_media', 'log_loss_oof', 'brier_oof', 'id'], ascending=[False, True, True, True]).copy()
    rank['ranking'] = np.arange(1, 19)
    winners = rank.assign(algoritmo=rank.booster.str.rsplit('_F', n=1).str[0]).groupby('algoritmo', sort=False).head(1)
    featured = list(dict.fromkeys([*rank.head(3).id, *winners.id]))
    diagnostic_names = list(dict.fromkeys([GLOBAL, PRIMARY, *featured, *['ENS_'+metadata[n]['booster'] for n in featured]]))
    segment_rows, correlation_rows, dec_rows, pairs_rows = [], [], [], []
    masks = populations(data)
    for name in diagnostic_names:
        for label, mask in masks.items():
            frame = pd.DataFrame({'RECARGA': data.RECARGA.to_numpy()[mask], 'probabilidad': probs[name][mask]})
            m = metricas_segmento(frame, label)
            refs = {label_: metricas_segmento(pd.DataFrame({'RECARGA': frame.RECARGA, 'probabilidad': probs[ref][mask]}), label)
                    for label_, ref in [('global', GLOBAL), ('screening', PRIMARY)]}
            segment_rows.append({'id': name, 'segmento': label, **{k:m[k] for k in ['n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','estado']},
                                 **{f'delta_auc_vs_{key}': m['roc_auc']-r['roc_auc'] for key,r in refs.items()}})
        frame = data[['RECARGA','EDAD','ANTIG']].copy(); frame['probabilidad'] = probs[name]
        frame['grupo_edad'] = np.where(data.EDAD.eq(80), 'EDAD=80', 'Otras edades')
        frame['grupo_antig'] = np.select([data.ANTIG.le(3),data.ANTIG.le(12)], ['Nuevos','Medios'], default='Antiguos')
        frame['grupo_cruzado'] = frame.grupo_edad+' | '+frame.grupo_antig
        for col, dimension in [('grupo_edad','Edad'),('grupo_antig','Antigüedad'),('grupo_cruzado','Edad × antigüedad')]:
            pairs, dec = descomponer_auc(frame, col, dimension)
            pairs['id'] = name; dec['id'] = name; pairs_rows.append(pairs); dec_rows.append(dec)
    for name in featured:
        b, n = metadata[name]['booster'], metadata[name]['neurona']
        for group, mask in masks.items():
            y = data.RECARGA.to_numpy(dtype=float)[mask]; pb = data[b].to_numpy()[mask]; pn = data[n].to_numpy()[mask]
            rb, rn = y-pb, y-pn
            correlation_rows.append({'id': name, 'booster': b, 'neurona': n, 'segmento': group,
                'n': len(y), 'positivos': int(y.sum()), 'negativos': int(len(y)-y.sum()), 'prevalencia': float(y.mean()),
                'pearson_probabilidades': pd.Series(pb).corr(pd.Series(pn)),
                'spearman_probabilidades': pd.Series(pb).corr(pd.Series(pn),method='spearman'),
                'pearson_residuos': pd.Series(rb).corr(pd.Series(rn)),
                'spearman_residuos': pd.Series(rb).corr(pd.Series(rn),method='spearman')})
    tables = {'comparacion_general': summary, 'metricas_rankings': rank, 'metricas_por_fold': fold_table,
              'metricas_interacciones': pd.DataFrame(interactions), 'metricas_interacciones_por_fold': pd.DataFrame(interactions_fold),
              'metricas_por_segmento': pd.DataFrame(segment_rows), 'metricas_correlaciones': pd.DataFrame(correlation_rows),
              'metricas_descomposicion_auc': pd.concat(dec_rows, ignore_index=True), 'metricas_pares_auc': pd.concat(pairs_rows, ignore_index=True)}
    controls = [{'control': label, 'estado':'PASS'} for label in ['Hashes de fuentes', 'Alineación ID/RECARGA/fold', '117043 filas y cinco folds',
                '18 candidatas; seis referencias FE', 'Pesos fijos y float64', 'Referencias AUC verificadas', 'Cero entrenamientos; solo OOF']]
    tables['metricas_controles'] = pd.DataFrame(controls)
    for name, table in tables.items(): table.to_csv(out/(name+'.csv'), index=False, float_format='%.17g')
    saved = data[['row_index','ID','RECARGA','EDAD','ANTIG','fold']].copy()
    for name, p in probs.items(): saved[name] = p
    saved.to_csv(out/'predicciones_oof.csv', index=False, float_format='%.17g')
    plot_results(out, rank, tables['metricas_interacciones'], fold_table, summary, featured)
    for path, expected in sources.items(): assert digest(ROOT/path) == expected, path
    manifest = {'status':'complete', 'run_id':out.name, 'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'rows':len(data), 'new_candidates':18, 'reused_probability_columns':12,
        'auxiliary_new_corner_combinations':6, 'score_rows':len(summary), 'featured':featured,
        'primary_reference':PRIMARY, 'provisional_best_candidate':rank.iloc[0].id,
        'sources':sources, 'code_hashes':source_code_hashes(), 'notebook_source_sha256':notebook_hash(),
        'new_model_fit_count':0, 'models_loaded':False, 'holdout_used':False,'kaggle_test_used':False,
        'weight_optimization':False,'family_combinations':False,'independent_generalization_evaluation':False,
        'versions':{n:version(n) for n in ['numpy','pandas','scikit-learn','matplotlib']},
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in sorted(out.rglob('*')) if p.is_file()}}
    save_json(out/'manifiesto.json', manifest)
    return out


def plot_results(out, rank, interaction, folds, summary, featured):
    directory = out/'graficos'; directory.mkdir()
    def finish(fig, name):
        fig.tight_layout(); fig.savefig(directory/name, dpi=140, bbox_inches='tight'); plt.close(fig)
    for frame, metric, name, title in [(rank,'auc_cv_media','01_auc_mezclas.png','AUC CV de 18 mezclas, pesos 85/15'),
        (rank,'delta_auc_vs_mismo_booster','02_delta_booster.png','Delta vs mismo booster FE + MLP original'),
        (interaction,'interaccion_auc_cv','03_interaccion.png','Interacción descriptiva en AUC; sin interpretación causal')]:
        grid = frame.pivot(index='booster', columns='neurona', values=metric).reindex(index=BOOSTERS,columns=NEURONS)
        fig,ax=plt.subplots(figsize=(11,6)); values=grid.to_numpy()
        kw = {'cmap':'viridis'} if metric=='auc_cv_media' else {'cmap':'RdBu','vmin':-max(np.abs(values).max(),1e-6),'vmax':max(np.abs(values).max(),1e-6)}
        im=ax.imshow(values,aspect='auto',**kw);ax.set_xticks(range(3),NEURONS,rotation=15,ha='right');ax.set_yticks(range(6),BOOSTERS)
        for i in range(6):
            for j in range(3):ax.text(j,i,f'{values[i,j]:.6f}' if metric=='auc_cv_media' else f'{values[i,j]:+.6f}',ha='center',va='center',fontsize=9,
                                     bbox={'facecolor':'white','alpha':.7,'edgecolor':'none','pad':1})
        ax.set_title(title);fig.colorbar(im,ax=ax);finish(fig,name)
    fig,ax=plt.subplots(figsize=(11,5))
    for name in featured:
        f=folds.loc[folds.id.eq(name)].sort_values('fold')
        ax.plot(f.fold,f.delta_auc_vs_screening,marker='o',label=name.removeprefix('BLEND_'))
    ax.axhline(0,color='gray');ax.set(xlabel='Fold histórico',ylabel='Delta AUC vs líder del screening',title='Finalistas: resultados pareados por fold')
    ax.set_xticks(range(1,6));ax.legend(fontsize=7);finish(fig,'04_folds_finalistas.png')
    selected=summary.set_index('id').loc[[GLOBAL,PRIMARY,*featured]]
    fig,axes=plt.subplots(1,3,figsize=(20,5),sharey=True)
    for ax,metric in zip(axes,['auc_cv_media','log_loss_oof','brier_oof']):
        ax.scatter(selected[metric],range(len(selected)))
        ax.set_yticks(range(len(selected)),[n.removeprefix('BLEND_') for n in selected.index],fontsize=7)
        ax.set_title(metric+(' (mayor mejor)' if metric=='auc_cv_media' else ' (menor mejor)'))
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.6f'));ax.grid(axis='x',alpha=.2)
    finish(fig,'05_metricas_finalistas.png')


def verify_run(out):
    out=Path(out);m=load_json(out/'manifiesto.json')
    assert m['status']=='complete' and m['new_candidates']==18 and m['new_model_fit_count']==0 and not m['models_loaded']
    for path,expected in {**m['sources'],**m['code_hashes']}.items():assert digest(ROOT/path)==expected,path
    assert notebook_hash()==m['notebook_source_sha256']
    for path,expected in m['artifact_hashes'].items():assert digest(out/path)==expected,path
    oof=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    data,_,_,_,_=load_inputs()
    for col in ['row_index','ID','RECARGA','fold']:np.testing.assert_array_equal(oof[col],data[col])
    results=pd.read_csv(out/'comparacion_general.csv').set_index('id')
    for b in BOOSTERS:
        for n in NEURONS:
            name=f'BLEND_{b}__{n}'; expected=.85*data[b].to_numpy()+.15*data[n].to_numpy()
            np.testing.assert_allclose(oof[name],expected,atol=1e-15,rtol=0)
            metrics,_=score(data,oof[name].to_numpy())
            for k,v in metrics.items():assert np.isclose(v,results.loc[name,k],atol=1e-12,rtol=0),(name,k)
    interactions=pd.read_csv(out/'metricas_interacciones.csv')
    np.testing.assert_allclose(interactions.interaccion_auc_cv,interactions.auc_11-interactions.auc_10-interactions.auc_01+interactions.auc_00,atol=1e-14,rtol=0)
    return m


def get_or_run(run_id=None, new=False):
    """Primera ejecución: calcula. Siguientes: recupera resultado íntegro sin duplicarlo."""
    if run_id:
        out=PHASE/'00_resultados'/run_id
        assert out.resolve().parent==(PHASE/'00_resultados').resolve()
        verify_run(out);return out
    previous=sorted((PHASE/'00_resultados').glob('FE_BLEND_COMPONENTES_*/manifiesto.json'))
    if previous and not new:
        out=previous[-1].parent;verify_run(out);return out
    return run_blending()
