"""Comparación acotada de nueve blends; reutiliza OOF y no entrena ni optimiza pesos."""
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import argparse
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd

from benchmark_mlp import ROOT, PHASE, digest, load_json, save_json, relative
from aporte_mlp_s import read_frozen, simple_metrics, bootstrap_primary, CONFIG as PREVIOUS_CONFIG
from analisis_mlp import masks
sys.path.insert(0, str(ROOT/'05_Evaluacion_errores_SUB_001'))
from metricas_oof import metricas_segmento

CONFIG = {'boosters':['XGBP_06','CAT_07','LGB_06'], 'mlp':'MLP_S', 'mlp_weights':[0.10,0.15,0.20],
    'formula':'(1-w) * p_booster + w * p_MLP_S', 'baseline':'XGBP_06_MLP_S_15pct',
    'context_reference':'XGBP_06_MLP_S_17pct', 'auc_equivalence_tolerance':0.00001,
    'decision':'Among nine fixed blends within 0.00001 of best mean AUC: min log loss, then Brier, then weight and booster.',
    'bootstrap':PREVIOUS_CONFIG['bootstrap'], 'gain_contrast_weight':0.15,
    'gain_contrasts':[['LGB_06','XGBP_06'],['CAT_07','XGBP_06'],['LGB_06','CAT_07']],
    'bootstrap_scope':'conditional frozen scores; no training uncertainty, selection or multiplicity correction',
    'prior_blends_run':'APORTE_MLPS_20261130_032221_820985',
    'prior_weight_run':'PESOS_MLPS_20261130_144052_952531', 'new_weight_search':False}


def blend_name(booster, percent):
    return f'{booster}_MLP_S_{percent:02d}pct'


def specifications():
    result=[{'modelo':t,'booster':t,'peso_mlp':0.,'tipo':'individual'} for t in CONFIG['boosters']]
    result.append({'modelo':'MLP_S','booster':None,'peso_mlp':1.,'tipo':'individual'})
    result.extend({'modelo':blend_name(t,int(w*100)),'booster':t,'peso_mlp':w,'tipo':'mezcla_fija'}
                  for t in CONFIG['boosters'] for w in CONFIG['mlp_weights'])
    result.append({'modelo':CONFIG['context_reference'],'booster':'XGBP_06','peso_mlp':.17,'tipo':'contexto_83_17'})
    return result


def load_inputs():
    original,sources=read_frozen()
    meta=['row_index','ID','RECARGA','EDAD','ANTIG','fold']
    data=original[[*meta,*CONFIG['boosters'],'MLP_S']].copy()
    directory2=PHASE/'00_resultados'/CONFIG['prior_blends_run']
    directory3=PHASE/'00_resultados'/CONFIG['prior_weight_run']
    manifest=load_json(directory3/'manifiesto.json')
    assert manifest['selection']['recommended_weight_percent']==15
    assert load_json(directory2/'configuracion.json')==PREVIOUS_CONFIG
    needed=['predicciones_oof_finalistas.csv','metricas_por_fold.csv','comparacion_general.csv','configuracion.json']
    for filename in needed:
        assert digest(directory3/filename)==manifest['artifact_hashes'][filename],filename
    tables={}
    for label,folder,prediction in [('02',directory2,'predicciones_oof.csv'),('03',directory3,'predicciones_oof_finalistas.csv')]:
        tables[label]={'pred':pd.read_csv(folder/prediction,float_precision='round_trip'),
                       'folds':pd.read_csv(folder/'metricas_por_fold.csv'),
                       'summary':pd.read_csv(folder/'comparacion_general.csv')}
        for col in meta:
            np.testing.assert_array_equal(tables[label]['pred'][col],original[col])
        for filename in [prediction,'metricas_por_fold.csv','comparacion_general.csv','configuracion.json']:
            sources[relative(folder/filename)]=digest(folder/filename)
    sources[relative(directory3/'manifiesto.json')]=digest(directory3/'manifiesto.json')
    cache,provenance={},[]
    for spec in specifications():
        model,tree,w=spec['modelo'],spec['booster'],spec['peso_mlp']
        if spec['tipo']=='individual':
            label,source_column='02',model
        elif tree=='XGBP_06':
            label,source_column='03',f'XGBP_MLPS_{round(w*100):03d}pct'
        elif w in [.1,.2]:
            label,source_column='02',model
        else:
            label,source_column=None,None
        expected=(1-w)*original[tree]+w*original.MLP_S if tree else original.MLP_S
        if label:
            source=tables[label]
            np.testing.assert_array_equal(source['pred'][source_column],expected)
            data[model]=source['pred'][source_column].to_numpy()
            source_folds=source['folds'].loc[source['folds'].modelo.eq(source_column)].sort_values('fold')
            assert len(source_folds)==5 and source_folds.fold.tolist()==[1,2,3,4,5]
            cache[model]={'folds':source_folds,'summary':source['summary'].loc[source['summary'].modelo.eq(source_column)].iloc[0]}
        else:
            data[model]=expected
        provenance.append({**spec,'prediccion_reutilizada':label is not None,
            'ejecucion_origen':CONFIG['prior_blends_run'] if label=='02' else CONFIG['prior_weight_run'] if label=='03' else 'combinación lineal nueva',
            'columna_origen':source_column,'formula_exacta_verificada':True,
            'metricas_previas_disponibles':label is not None})
    assert sum(x['tipo']=='mezcla_fija' and x['prediccion_reutilizada'] for x in provenance)==7
    return data,cache,sources,provenance


def plots(out,summary,folds,segments,contrasts):
    folder=out/'graficos';folder.mkdir(exist_ok=True)
    def finish(fig,filename):
        fig.tight_layout();fig.savefig(folder/filename,dpi=140,bbox_inches='tight');plt.close(fig)
    baseline=summary.set_index('modelo').loc[CONFIG['baseline']]
    context=summary.set_index('modelo').loc[CONFIG['context_reference']]
    fig,ax=plt.subplots(figsize=(10,5))
    for tree in CONFIG['boosters']:
        part=summary.loc[summary.booster.eq(tree)&summary.tipo.isin(['individual','mezcla_fija'])].sort_values('peso_mlp')
        ax.plot(part.peso_mlp,part.auc_cv_media,marker='o',label=tree)
    ax.axhline(baseline.auc_cv_media,color='gray',linestyle='--',label='Baseline XGBoost 85/15')
    ax.scatter([.17],[context.auc_cv_media],marker='*',s=130,color='black',label='Referencia XGBoost 83/17')
    ax.set(xlabel='Peso de MLP_S (puntos evaluados)',ylabel='ROC AUC CV medio',xticks=[0,.1,.15,.2],title='AUC absoluto por booster; líneas como guía entre puntos')
    ax.legend(fontsize=8);finish(fig,'01_auc_por_booster.png')
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for tree in CONFIG['boosters']:
        part=summary.loc[summary.booster.eq(tree)&summary.tipo.eq('mezcla_fija')].sort_values('peso_mlp')
        axes[0].plot(part.peso_mlp,part.delta_auc_cv_vs_booster,marker='o',label=tree)
    axes[0].set(xlabel='Peso de MLP_S',ylabel='Delta AUC CV vs booster individual',xticks=[.1,.15,.2],title='Aporte incremental; distinto del AUC absoluto')
    axes[0].legend(fontsize=8)
    for i,row in enumerate(contrasts.itertuples()):
        axes[1].plot([row.limite_inferior,row.limite_superior],[i,i],color='tab:blue')
        axes[1].scatter([row.estimacion],[i])
    axes[1].axvline(0,color='gray',linestyle='--')
    axes[1].set_yticks(range(len(contrasts)),contrasts.contraste)
    axes[1].set(xlabel='Diferencia entre ganancias de AUC, peso común 15 %',title='Intervalos bootstrap condicionales; sin ajuste por selección')
    finish(fig,'02_aporte_incremental.png')
    blends=summary.loc[summary.tipo.eq('mezcla_fija')]
    names=[CONFIG['baseline'],CONFIG['context_reference']]
    for tree in CONFIG['boosters']:
        names.append(blends.loc[blends.booster.eq(tree)].sort_values('auc_cv_media',ascending=False).iloc[0].modelo)
    names=list(dict.fromkeys(names));part=summary.set_index('modelo').loc[names]
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ax,metric,title in zip(axes,['auc_cv_media','log_loss_oof','brier_oof'],['AUC CV: mayor es mejor','Log loss OOF: menor es mejor','Brier OOF: menor es mejor']):
        ax.scatter(part[metric],range(len(part)))
        ax.axvline(baseline[metric],color='gray',linestyle='--')
        ax.set_yticks(range(len(part)),part.index,fontsize=7)
        ax.set(xlabel=metric,title=title)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.6f'))
        ax.tick_params(axis='x',labelsize=8)
        ax.invert_yaxis()
    finish(fig,'03_metricas_finalistas.png')
    names=blends.modelo.tolist()
    pivot=segments.loc[segments.modelo.isin(names)&segments.segmento.ne('General')].pivot(index='segmento',columns='modelo',values='delta_auc_vs_baseline').reindex(columns=names)
    fig,ax=plt.subplots(figsize=(14,8));limit=float(np.nanmax(np.abs(pivot.to_numpy())))
    im=ax.imshow(pivot.to_numpy(),cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    labels=[f'{n.split("_MLP_S_")[0]}\n{n.split("_MLP_S_")[1]}' for n in names]
    ax.set_xticks(range(len(names)),labels,fontsize=8);ax.set_yticks(range(len(pivot)),pivot.index)
    for i in range(len(pivot)):
        for j in range(len(names)):
            ax.text(j,i,f'{pivot.iloc[i,j]:+.6f}',ha='center',va='center',fontsize=7)
    ax.set_title('Delta AUC OOF por población frente al baseline XGBoost 85/15')
    fig.colorbar(im,ax=ax,label='Delta AUC dentro del mismo segmento');finish(fig,'04_delta_auc_segmentos.png')


def run_experiment():
    started=perf_counter()
    run_id=datetime.now(timezone.utc).strftime('COMP_BLEND_%Y%m%d_%H%M%S_%f')
    out=PHASE/'00_resultados'/run_id;out.mkdir(parents=True,exist_ok=False)
    save_json(out/'configuracion.json',CONFIG)
    data,cache,sources,provenance=load_inputs()
    specs=specifications();fold_records=[];summary_records=[]
    base=data[CONFIG['baseline']].to_numpy();y=data.RECARGA.to_numpy()
    for spec in specs:
        model,tree=spec['modelo'],spec['booster'];p=data[model].to_numpy()
        for fold in range(1,6):
            mask=data.fold.eq(fold).to_numpy();current=simple_metrics(y[mask],p[mask])
            if model in cache:
                registered=cache[model]['folds'].loc[cache[model]['folds'].fold.eq(fold)].iloc[0]
                for metric in current:
                    assert np.isclose(current[metric],registered[metric],atol=1e-12,rtol=0),(model,fold,metric)
                current={metric:float(registered[metric]) for metric in current}
            baseline=simple_metrics(y[mask],base[mask])
            own=simple_metrics(y[mask],data.loc[mask,tree].to_numpy()) if tree else None
            fold_records.append({**spec,'fold':fold,'n':int(mask.sum()),**current,
                'delta_auc_vs_booster':current['roc_auc']-own['roc_auc'] if own else np.nan,
                'delta_auc_vs_baseline':current['roc_auc']-baseline['roc_auc'],
                'delta_log_loss_vs_baseline':current['log_loss']-baseline['log_loss'],
                'delta_brier_vs_baseline':current['brier_score']-baseline['brier_score']})
        part=pd.DataFrame(fold_records[-5:]);overall=simple_metrics(y,p)
        if model in cache:
            old=cache[model]['summary']
            for column,metric in [('auc_cv_media',part.roc_auc.mean()),('auc_oof',overall['roc_auc']),('log_loss_oof',overall['log_loss']),('brier_oof',overall['brier_score'])]:
                assert np.isclose(old[column],metric,atol=1e-12,rtol=0),(model,column)
        summary_records.append({**spec,'auc_cv_media':float(part.roc_auc.mean()),'auc_cv_std':float(part.roc_auc.std(ddof=1)),
            'auc_cv_min':float(part.roc_auc.min()),'auc_cv_max':float(part.roc_auc.max()),'auc_oof':overall['roc_auc'],
            'log_loss_oof':overall['log_loss'],'brier_oof':overall['brier_score'],
            'delta_auc_cv_vs_booster':float(part.delta_auc_vs_booster.mean()) if tree else np.nan,
            'delta_auc_cv_vs_baseline':float(part.delta_auc_vs_baseline.mean()),
            'folds_mejora_booster':int(part.delta_auc_vs_booster.gt(0).sum()) if tree else np.nan,
            'folds_mejora_baseline':int(part.delta_auc_vs_baseline.gt(0).sum()),
            'folds_mejora_ambas':int((part.delta_auc_vs_booster.gt(0)&part.delta_auc_vs_baseline.gt(0)).sum()) if tree else np.nan})
    folds,summary=pd.DataFrame(fold_records),pd.DataFrame(summary_records)
    baseline_row=summary.set_index('modelo').loc[CONFIG['baseline']]
    assert np.isclose(baseline_row.auc_cv_media,.9189879136863282,atol=1e-12,rtol=0)
    mixes=summary.loc[summary.tipo.eq('mezcla_fija')]
    best=mixes.sort_values(['auc_cv_media','log_loss_oof','brier_oof'],ascending=[False,True,True]).iloc[0]
    eligible=mixes.loc[mixes.auc_cv_media.ge(best.auc_cv_media-CONFIG['auc_equivalence_tolerance'])]
    recommended=eligible.sort_values(['log_loss_oof','brier_oof','peso_mlp','booster']).iloc[0]
    marginal=mixes.sort_values('delta_auc_cv_vs_booster',ascending=False).iloc[0]
    selection={'best_absolute_blend':best.modelo,'largest_incremental_blend':marginal.modelo,
        'recommended_blend':recommended.modelo,'keep_baseline':recommended.modelo==CONFIG['baseline'],
        'practically_equivalent_blends':eligible.modelo.tolist(),'rule':CONFIG['decision']}
    summary.to_csv(out/'comparacion_general.csv',index=False)
    folds.to_csv(out/'metricas_por_fold.csv',index=False)
    pd.DataFrame(provenance).to_csv(out/'metricas_procedencia.csv',index=False)
    segment_records,segment_folds=[],[]
    for spec in specs:
        model,tree=spec['modelo'],spec['booster']
        diagnostic=data[['RECARGA']].copy();diagnostic['probabilidad']=data[model]
        for segment,mask in masks(data).items():
            record=metricas_segmento(diagnostic.loc[mask],segment)
            b=simple_metrics(y[mask],base[mask]);t=simple_metrics(y[mask],data.loc[mask,tree].to_numpy()) if tree else None
            segment_records.append({**spec,**record,'delta_auc_vs_baseline':record['roc_auc']-b['roc_auc'],
                'delta_auc_vs_booster':record['roc_auc']-t['roc_auc'] if t else np.nan,
                'delta_log_loss_vs_baseline':record['log_loss']-b['log_loss'],
                'delta_brier_vs_baseline':record['brier_score']-b['brier_score']})
            for fold in range(1,6):
                ix=mask&data.fold.eq(fold).to_numpy();m=simple_metrics(y[ix],data.loc[ix,model].to_numpy());b=simple_metrics(y[ix],base[ix])
                segment_folds.append({**spec,'segmento':segment,'fold':fold,'n':int(ix.sum()),**m,
                    'delta_auc_vs_baseline':m['roc_auc']-b['roc_auc']})
    segments=pd.DataFrame(segment_records);segments.to_csv(out/'metricas_por_segmento.csv',index=False)
    pd.DataFrame(segment_folds).to_csv(out/'metricas_segmentos_por_fold.csv',index=False)
    # Misma semilla, estratos y orden de filas: réplicas realmente pareadas entre familias.
    gains={};bootstrap_tables=[]
    for tree in CONFIG['boosters']:
        replicas=bootstrap_primary(data,blend_name(tree,15),tree)
        gains[tree]=replicas.delta_auc_cv_media.to_numpy()
        replicas['booster']=tree;bootstrap_tables.append(replicas)
    contrasts=[];indexed=summary.set_index('modelo')
    for left,right in CONFIG['gain_contrasts']:
        delta=gains[left]-gains[right]
        estimate=indexed.loc[blend_name(left,15),'delta_auc_cv_vs_booster']-indexed.loc[blend_name(right,15),'delta_auc_cv_vs_booster']
        pivot=folds.pivot(index='fold',columns='modelo',values='delta_auc_vs_booster')
        point=pivot[blend_name(left,15)]-pivot[blend_name(right,15)]
        contrasts.append({'contraste':left+' − '+right,'peso_mlp':.15,'estimacion':float(estimate),
            'limite_inferior':float(np.quantile(delta,.025)),'limite_superior':float(np.quantile(delta,.975)),
            'folds_diferencia_positiva':int(point.gt(0).sum()),'delta_fold_min':float(point.min()),
            'delta_fold_max':float(point.max()),'replicas':1000,'ajuste_seleccion_o_multiplicidad':False})
    contrasts=pd.DataFrame(contrasts);contrasts.to_csv(out/'metricas_contrastes_aporte.csv',index=False)
    pd.concat(bootstrap_tables,ignore_index=True).to_csv(out/'bootstrap_ganancias.csv',index=False)
    gain_rows=summary.loc[summary.tipo.eq('mezcla_fija')&summary.peso_mlp.eq(.15)].sort_values('delta_auc_cv_vs_booster',ascending=False)
    gain_rows.to_csv(out/'metricas_aporte_peso_comun.csv',index=False)
    relevant={CONFIG['baseline'],CONFIG['context_reference'],blend_name('CAT_07',15),blend_name('LGB_06',15)}
    relevant.update(mixes.loc[mixes.booster.eq(t)].sort_values('auc_cv_media',ascending=False).iloc[0].modelo for t in CONFIG['boosters'])
    data[['row_index','ID','RECARGA','EDAD','ANTIG','fold',*sorted(relevant)]].to_csv(out/'predicciones_oof_candidatos.csv',index=False,float_format='%.17g')
    plots(out,summary,folds,segments,contrasts)
    assert all(digest(ROOT/p)==h for p,h in sources.items())
    code_paths=[Path(__file__),PHASE/'soporte/aporte_mlp_s.py',PHASE/'soporte/analisis_mlp.py',PHASE/'soporte/benchmark_mlp.py',ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']
    manifest={'run_id':run_id,'created_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(data),'selection':selection,
        'sources':sources,'specifications':specs,'prior_prediction_reuse_count':12,'new_linear_combination_count':2,
        'fixed_blend_count':9,'individual_reference_count':4,'context_reference_count':1,'new_model_fits':0,
        'new_weight_search':False,'holdout_used':False,'kaggle_test_used':False,'submission_performed':False,
        'bootstrap_paired_across_families':True,'bootstrap_corrects_selection_bias':False,
        'relevant_oof_columns':sorted(relevant),'seconds_total':perf_counter()-started,
        'code_hashes':{relative(p):digest(p) for p in code_paths},
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}}
    save_json(out/'manifiesto.json',manifest)
    verify(out)
    print('RESULTADOS:',out,flush=True)
    return out


def verify(out):
    out=Path(out);manifest=load_json(out/'manifiesto.json')
    assert load_json(out/'configuracion.json')==CONFIG
    for paths,base in [(manifest['sources'],ROOT),(manifest['code_hashes'],ROOT),(manifest['artifact_hashes'],out)]:
        for p,h in paths.items():assert digest(base/p)==h,p
    data,cache,_,provenance=load_inputs()
    summary=pd.read_csv(out/'comparacion_general.csv').set_index('modelo');folds=pd.read_csv(out/'metricas_por_fold.csv')
    assert len(summary)==14 and len(folds)==70 and len(summary.loc[summary.tipo.eq('mezcla_fija')])==9
    y=data.RECARGA.to_numpy();b=data[CONFIG['baseline']].to_numpy()
    for spec in specifications():
        model=spec['modelo'];p=data[model].to_numpy()
        measured=[]
        for fold in range(1,6):
            ix=data.fold.eq(fold).to_numpy();m=simple_metrics(y[ix],p[ix]);reference=simple_metrics(y[ix],b[ix])
            row=folds.loc[folds.modelo.eq(model)&folds.fold.eq(fold)].iloc[0]
            for metric in m:assert np.isclose(m[metric],row[metric],atol=1e-12,rtol=0),(model,metric)
            assert np.isclose(m['roc_auc']-reference['roc_auc'],row.delta_auc_vs_baseline,atol=1e-12,rtol=0)
            measured.append(m['roc_auc'])
        assert np.isclose(np.mean(measured),summary.loc[model,'auc_cv_media'],atol=1e-12,rtol=0)
    saved=pd.read_csv(out/'predicciones_oof_candidatos.csv',float_precision='round_trip')
    for col in ['row_index','ID','RECARGA','EDAD','ANTIG','fold',*manifest['relevant_oof_columns']]:
        np.testing.assert_array_equal(saved[col],data[col])
    replicas=pd.read_csv(out/'bootstrap_ganancias.csv');contrasts=pd.read_csv(out/'metricas_contrastes_aporte.csv')
    for (left,right),row in zip(CONFIG['gain_contrasts'],contrasts.itertuples()):
        a=replicas.loc[replicas.booster.eq(left)].sort_values('replica').delta_auc_cv_media.to_numpy()
        b=replicas.loc[replicas.booster.eq(right)].sort_values('replica').delta_auc_cv_media.to_numpy()
        assert len(a)==len(b)==1000
        np.testing.assert_allclose([row.limite_inferior,row.limite_superior],np.quantile(a-b,[.025,.975]),atol=1e-12,rtol=0)
    return {'status':'passed','rows':len(data),'configurations':14,'fixed_blends':9,'reused_blends':7,
        'new_linear_combinations':2,'fold_metrics_checked':70,'base_oof_and_folds_unchanged':True,
        'new_model_fits':0,'new_weight_search':False,'holdout_or_kaggle_used':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ejecutar',action='store_true');group.add_argument('--verificar',type=Path)
    args=parser.parse_args()
    if args.ejecutar:run_experiment()
    else:print(verify(args.verificar))
