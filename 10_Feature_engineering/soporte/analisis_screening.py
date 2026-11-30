"""Métricas pareadas, segmentos y gráficos del screening, sin ajustar modelos."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from screening_features import (ROOT, PHASE, MODELS, specifications, read_context, validate_receipt,
                                probability, index_hash, digest, load_json, save_json, predict_saved)
from feature_engineering import FeatureConfig, transform_features
from diagnostico_features import populations
from aporte_mlp_s import simple_metrics
sys.path.insert(0,str(ROOT/'05_Evaluacion_errores_SUB_001'))
from metricas_oof import descomponer_auc


def classify(delta,wins,losses,threshold):
    if delta>threshold and wins>=4: return 'Prometedora'
    if delta < -threshold and losses>=4: return 'Perjudicial bajo configuración actual'
    return 'Incierta o prácticamente neutra'


def all_scores(data, assignment, p):
    folds=[]
    y=data.RECARGA.to_numpy()
    for f in range(1,6):
        mask=assignment==f
        folds.append({'fold':f,**simple_metrics(y[mask],p[mask])})
    auc=np.array([r['roc_auc'] for r in folds])
    losses=simple_metrics(y,p)
    return {'auc_cv_media':float(auc.mean()),'auc_cv_std':float(auc.std(ddof=1)),
            'auc_cv_min':float(auc.min()),'auc_cv_max':float(auc.max()),'auc_oof_agrupado':losses['roc_auc'],
            'log_loss_oof':losses['log_loss'],'brier_oof':losses['brier_score']},folds


def build_analysis(out):
    out=Path(out)
    train_manifest=load_json(out/'manifiesto_entrenamiento.json')
    assert train_manifest['status']=='complete'
    config=load_json(out/'configuraciones.json')
    data,assignment,_,_,baselines,historical,_,sources=read_context()
    assert sources==train_manifest['sources']
    for name,expected in train_manifest['artifact_hashes'].items(): assert digest(out/name)==expected,name
    for name,expected in train_manifest['code_hashes'].items(): assert digest(ROOT/name)==expected,name
    frozen=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    for col in ['ID','RECARGA','EDAD','ANTIG']: np.testing.assert_array_equal(data[col],frozen[col])
    np.testing.assert_array_equal(frozen.row_index,np.arange(len(data)))
    np.testing.assert_array_equal(frozen.fold,assignment)
    for model,p in baselines.items(): np.testing.assert_array_equal(frozen[model],p)
    specs=specifications(); spec_by_id={s['id']:s for s in specs}
    scores={m:frozen[m].to_numpy() for m in [*MODELS,*spec_by_id]}
    ensemble_metadata={}
    for model in MODELS[:-1]:
        name=f'ENS_ORIGINAL_{model}'
        scores[name]=.85*baselines[model]+.15*baselines['MLP_S']
        ensemble_metadata[name]={'modelo_base':model,'familia':'ORIGINAL','modo':'original','id_individual':model}
    global_ref='ENS_ORIGINAL_XGBP_06'
    for spec in specs:
        name='ENS_'+spec['id']
        if spec['modelo_base']=='MLP_S':
            scores[name]=.85*baselines['XGBP_06']+.15*scores[spec['id']]
        else:
            scores[name]=.85*scores[spec['id']]+.15*baselines['MLP_S']
        ensemble_metadata[name]={**spec,'id_individual':spec['id']}
    cached={name:all_scores(data,assignment,p) for name,p in scores.items()}
    assert np.isclose(cached[global_ref][0]['auc_cv_media'],.9189879136863282,atol=1e-12,rtol=0)
    summary, folds, training_rows = [], [], []
    for spec in specs:
        for f in range(1,6):
            folder=out/'modelos'/spec['id']/f'fold_{f}'
            receipt=validate_receipt(folder,'resultado.json',train_manifest['context_token'])
            training_rows.append(receipt['metrics'])
    training=pd.DataFrame(training_rows)
    pd.DataFrame([{k:v for k,v in row.items() if k!='warnings'} for row in training_rows]).to_csv(out/'metricas_entrenamiento.csv',index=False)
    warning_records=[{'id':row['id'],'fold':row['fold'],**w} for row in training_rows for w in row['warnings']]
    pd.DataFrame(warning_records,columns=['id','fold','tipo','mensaje']).to_csv(out/'metricas_advertencias.csv',index=False)
    for name,p in scores.items():
        is_ensemble=name in ensemble_metadata
        if is_ensemble:
            meta=ensemble_metadata[name]
            original=meta['familia']=='ORIGINAL'
            base=global_ref if meta['modelo_base']=='MLP_S' else 'ENS_ORIGINAL_'+meta['modelo_base']
        else:
            original=name in MODELS
            meta={'modelo_base':name,'familia':'ORIGINAL','modo':'original'} if original else spec_by_id[name]
            base=meta['modelo_base']
        current,per_fold=cached[name]
        reference=cached[base]
        global_values=cached[global_ref]
        da=np.array([a['roc_auc']-b['roc_auc'] for a,b in zip(per_fold,reference[1])])
        dg=np.array([a['roc_auc']-b['roc_auc'] for a,b in zip(per_fold,global_values[1])])
        row={'id':name,**{k:meta[k] for k in ['modelo_base','familia','modo']},
             'tipo':'ensemble' if is_ensemble else 'individual','es_referencia':original,'referencia':base,
             **current,'delta_auc_vs_referencia':float(da.mean()),'delta_auc_vs_global':float(dg.mean()),
             'delta_log_loss_vs_referencia':current['log_loss_oof']-reference[0]['log_loss_oof'],
             'delta_brier_vs_referencia':current['brier_oof']-reference[0]['brier_oof'],
             'delta_log_loss_vs_global':current['log_loss_oof']-global_values[0]['log_loss_oof'],
             'delta_brier_vs_global':current['brier_oof']-global_values[0]['brier_oof'],
             'folds_mejora_referencia':int((da>0).sum()),'folds_empeora_referencia':int((da<0).sum()),
             'folds_mejora_global':int((dg>0).sum()),'delta_fold_min':float(da.min()),'delta_fold_max':float(da.max())}
        if not original:
            individual=meta['id_individual'] if is_ensemble else name
            t=training.loc[training.id.eq(individual)]
            row.update(segundos_ajuste_nuevo=float(t.segundos_ajuste.sum()),segundos_inferencia=float(t.segundos_prediccion.sum()),
                       n_predictores=int(t.n_predictores.iloc[0]),
                       epocas_por_fold=','.join(str(int(e)) for e in t.epocas_seleccionadas) if meta['modelo_base']=='MLP_S' else '')
            if not is_ensemble:
                row.update(auc_ajuste_media=float(t.auc_ajuste.mean()),brecha_auc_media=float(t.brecha_auc.mean()))
        elif not is_ensemble:
            t=historical.loc[historical.modelo.eq(name)]
            row.update(auc_ajuste_media=float(t.auc_ajuste.mean()),brecha_auc_media=float((t.auc_ajuste-t.auc_validacion).mean()),
                       segundos_ajuste_nuevo=0.0,segundos_inferencia=0.0,n_predictores=14)
        row['clasificacion']='Referencia congelada' if original else classify(row['delta_auc_vs_referencia'],row['folds_mejora_referencia'],row['folds_empeora_referencia'],config['exploratory_practical_delta_auc'])
        summary.append(row)
        for metrics,ref,g in zip(per_fold,reference[1],global_values[1]):
            folds.append({'id':name,'modelo_base':meta['modelo_base'],'familia':meta['familia'],'modo':meta['modo'],'tipo':row['tipo'],
                          **metrics,'delta_auc_vs_referencia':metrics['roc_auc']-ref['roc_auc'],
                          'delta_auc_vs_global':metrics['roc_auc']-g['roc_auc'],
                          'delta_log_loss_vs_referencia':metrics['log_loss']-ref['log_loss'],
                          'delta_brier_vs_referencia':metrics['brier_score']-ref['brier_score']})
    summary=pd.DataFrame(summary);folds=pd.DataFrame(folds)
    assert len(summary)==65 and len(folds)==325
    summary.to_csv(out/'comparacion_general.csv',index=False,float_format='%.17g')
    folds.to_csv(out/'metricas_por_fold.csv',index=False,float_format='%.17g')
    ranks=summary.loc[~summary.es_referencia].copy()
    ranks['ranking']=ranks.groupby(['tipo','modelo_base']).auc_cv_media.rank(method='min',ascending=False).astype(int)
    ranks.sort_values(['tipo','modelo_base','ranking']).to_csv(out/'metricas_rankings.csv',index=False,float_format='%.17g')
    comparison=[]
    for spec in specs:
        ind=summary.set_index('id').loc[spec['id']]
        ens=summary.set_index('id').loc['ENS_'+spec['id']]
        positive_i=ind.delta_auc_vs_referencia>0;positive_e=ens.delta_auc_vs_referencia>0
        label=('Mejora individual y del ensemble' if positive_i and positive_e else
               'Complementariedad sin mejora individual' if positive_e else
               'Mejora individual sin mejora del ensemble' if positive_i else 'Sin mejora en ambos criterios')
        comparison.append({**spec,'delta_individual':ind.delta_auc_vs_referencia,'delta_ensemble_local':ens.delta_auc_vs_referencia,
                           'delta_ensemble_global':ens.delta_auc_vs_global,'folds_individual':int(ind.folds_mejora_referencia),
                           'folds_ensemble_local':int(ens.folds_mejora_referencia),'folds_ensemble_global':int(ens.folds_mejora_global),
                           'clasificacion_individual':ind.clasificacion,'clasificacion_ensemble':ens.clasificacion,
                           'interpretacion_signo':label})
    comparison=pd.DataFrame(comparison)
    comparison.to_csv(out/'metricas_aporte_incremental.csv',index=False,float_format='%.17g')
    # Diagnósticos posteriores: poblaciones históricas y máscaras de actividad/pico, sin modelos específicos.
    masks=populations(data)
    peak=np.isclose(data.SEGUNDOS_TRAFICO_ANTERIOR,28938.672875,atol=1e-6,rtol=0)
    masks.update({'Pico llamadas anteriores':peak,'Fuera del pico':~peak,
                  'MB anterior cero':data.MB_TRAFICO_ANTERIOR.eq(0).to_numpy(),
                  'MB anterior positivo':data.MB_TRAFICO_ANTERIOR.gt(0).to_numpy(),
                  'Llamadas anteriores cero':data.SEGUNDOS_TRAFICO_ANTERIOR.eq(0).to_numpy(),
                  'Llamadas anteriores positivas':data.SEGUNDOS_TRAFICO_ANTERIOR.gt(0).to_numpy()})
    y=data.RECARGA.to_numpy();segments=[]
    for name,p in scores.items():
        meta=summary.set_index('id').loc[name]
        ref=scores[meta.referencia]
        for group,mask in masks.items():
            pos=int(y[mask].sum());n=int(mask.sum())
            m=simple_metrics(y[mask],p[mask]);r=simple_metrics(y[mask],ref[mask]);g=simple_metrics(y[mask],scores[global_ref][mask])
            segments.append({'id':name,'tipo':meta.tipo,'modelo_base':meta.modelo_base,'familia':meta.familia,'modo':meta.modo,
                             'segmento':group,'n':n,'positivos':pos,'negativos':n-pos,'prevalencia':pos/n,
                             **m,'delta_auc_vs_referencia':m['roc_auc']-r['roc_auc'],
                             'delta_auc_vs_global':m['roc_auc']-g['roc_auc'],
                             'delta_log_loss_vs_referencia':m['log_loss']-r['log_loss'],
                             'delta_brier_vs_referencia':m['brier_score']-r['brier_score'],
                             'estado_auc':'Definido' if 0<pos<n else 'No definido: falta alguna clase'})
    segments=pd.DataFrame(segments)
    segments.to_csv(out/'metricas_por_segmento.csv',index=False,float_format='%.17g')
    # Solo máximos descriptivos por modelo/tipo, más referencia, para no multiplicar descomposiciones sin decisión.
    featured=ranks.sort_values('auc_cv_media',ascending=False).groupby(['tipo','modelo_base']).head(1).id.tolist()
    featured=list(dict.fromkeys([global_ref,*featured]))
    decomp,pair_tables=[],[]
    for name in featured:
        frame=data[['RECARGA','EDAD','ANTIG']].copy();frame['probabilidad']=scores[name]
        frame['grupo_edad']=np.where(data.EDAD.eq(80),'EDAD=80','Otras edades')
        frame['grupo_antig']=np.select([data.ANTIG.le(3),data.ANTIG.le(12)],['Nuevos','Medios'],default='Antiguos')
        frame['grupo_cruzado']=frame.grupo_edad+' | '+frame.grupo_antig
        for col,dimension in [('grupo_edad','Edad'),('grupo_antig','Antigüedad'),('grupo_cruzado','Edad × antigüedad')]:
            pairs,dec=descomponer_auc(frame,col,dimension)
            pairs['id']=name;dec['id']=name;pair_tables.append(pairs);decomp.append(dec)
    pd.concat(decomp,ignore_index=True).to_csv(out/'metricas_descomposicion_auc.csv',index=False)
    pd.concat(pair_tables,ignore_index=True).to_csv(out/'metricas_pares_auc.csv',index=False)
    ensemble_frame=frozen[['row_index','ID','RECARGA','EDAD','ANTIG','fold']].copy()
    for name in ensemble_metadata: ensemble_frame[name]=scores[name]
    ensemble_frame.to_csv(out/'predicciones_ensembles.csv',index=False,float_format='%.17g')
    histories=[]
    original_path=ROOT/'08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466/historiales_entrenamiento.csv'
    orig=pd.read_csv(original_path);orig=orig.loc[orig.modelo.eq('MLP_S')].copy();orig['id']='MLP_S'
    histories.append(orig)
    for spec in specs:
        if spec['modelo_base']=='MLP_S':
            for f in range(1,6):
                for stage,file in [('seleccion_interna','historial_interno.csv'),('reajuste_externo','historial_reajuste.csv')]:
                    h=pd.read_csv(out/'modelos'/spec['id']/f'fold_{f}'/file)
                    h['id']=spec['id'];h['etapa']=stage;histories.append(h)
    history=pd.concat(histories,ignore_index=True)
    history.to_csv(out/'historiales_neuronales.csv',index=False)
    plot_results(out,summary,folds,comparison,segments,history,training,historical)
    manifest={'status':'complete','training_manifest_sha256':digest(out/'manifiesto_entrenamiento.json'),
              'new_external_fits':145,'new_internal_neural_selection_fits':40,
              'baseline_global':global_ref,'featured_for_decomposition':featured,
              'classification_rule':config['classification_rule'],
              'exploratory_selection_on_reused_oof':True,'independent_generalization_evaluation':False,
              'weight_optimization_performed':False,'family_combinations_performed':False,
              'code_hashes':{p.relative_to(ROOT).as_posix():digest(p) for p in [Path(__file__),
                            ROOT/'08_Benchmark_MLP/soporte/aporte_mlp_s.py',
                            ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']},
              'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in sorted(out.glob('*.csv'))
                                if p.name not in train_manifest['artifact_hashes']}}
    nb=load_json(PHASE/'notebooks/02_screening_features.ipynb')
    nb_source=json.dumps([(c['cell_type'],c['source']) for c in nb['cells']],ensure_ascii=False).encode('utf-8')
    manifest['notebook_source_sha256']=sha256(nb_source).hexdigest()
    manifest['artifact_hashes'].update({p.relative_to(out).as_posix():digest(p) for p in sorted((out/'graficos').glob('*.png'))})
    save_json(out/'manifiesto_analisis.json',manifest)
    print('ANALISIS SCREENING COMPLETO',out,flush=True)


def plot_results(out,summary,folds,comparison,segments,history,training,historical):
    directory=out/'graficos';directory.mkdir(exist_ok=True)
    def finish(fig,name):
        fig.tight_layout();fig.savefig(directory/name,dpi=140,bbox_inches='tight');plt.close(fig)
    comparison=comparison.copy();comparison['variante']=comparison.familia+np.where(comparison.modo.eq('replace'),'_replace','')
    for metric,file,title in [('delta_individual','01_delta_individual.png','Delta AUC CV individual frente a su modelo original'),
                              ('delta_ensemble_local','02_delta_ensemble.png','Delta AUC CV de la mezcla frente a su ensemble histórico')]:
        grid=comparison.pivot(index='variante',columns='modelo_base',values=metric).reindex(columns=MODELS)
        fig,ax=plt.subplots(figsize=(9,7));v=float(np.nanmax(np.abs(grid.to_numpy()))) or .0001
        im=ax.imshow(grid,vmin=-v,vmax=v,cmap='RdBu');ax.set_xticks(range(4),MODELS);ax.set_yticks(range(len(grid)),grid.index)
        for i in range(len(grid)):
            for j in range(4):
                x=grid.iloc[i,j];ax.text(j,i,f'{x:+.6f}' if np.isfinite(x) else '—',ha='center',va='center',fontsize=8,
                                        color='white' if np.isfinite(x) and abs(x)>.55*v else 'black')
        ax.set_title(title+'\n—: no evaluado');fig.colorbar(im,ax=ax,shrink=.7);finish(fig,file)
    fig,ax=plt.subplots(figsize=(10,7))
    for model_position,m in enumerate(MODELS):
        g=comparison.loc[comparison.modelo_base.eq(m)];ax.scatter(g.delta_individual,g.delta_ensemble_local,label=m)
        for r in g.itertuples():
            if abs(r.delta_individual)>=.0005 or abs(r.delta_ensemble_local)>=.0001:
                ax.annotate(r.variante,(r.delta_individual,r.delta_ensemble_local),fontsize=7,
                            xytext=(4,(model_position-1)*8),textcoords='offset points')
    ax.axhline(0,color='gray');ax.axvline(0,color='gray');ax.set(xlabel='Delta individual',ylabel='Delta ensemble frente al mismo booster original',title='Mejora individual y complementariedad con pesos congelados');ax.legend();finish(fig,'03_aporte_vs_individual.png')
    fig,axes=plt.subplots(2,2,figsize=(15,9),sharey=True)
    for m,ax in zip(MODELS,axes.flat):
        names=comparison.loc[comparison.modelo_base.eq(m),'id'].tolist()
        for j,name in enumerate(names):
            g=folds.loc[folds.id.eq('ENS_'+name)];ax.scatter(np.full(5,j),g.delta_auc_vs_referencia,s=18)
        ax.axhline(0,color='gray');ax.set_xticks(range(len(names)),[n.removeprefix(m+'_') for n in names],rotation=35,ha='right');ax.set_title(m)
        ax.set_ylabel('Delta AUC de ensemble por fold vs referencia local')
    finish(fig,'04_deltas_por_fold.png')
    fig,axes=plt.subplots(3,3,figsize=(16,11),sharex=True)
    ids=['MLP_S',*comparison.loc[comparison.modelo_base.eq('MLP_S'),'id']]
    internal=history.loc[history.etapa.eq('seleccion_interna')]
    for name,ax in zip(ids,axes.flat):
        for f in range(1,6):
            h=internal.loc[internal.id.eq(name)&internal.fold.eq(f)]
            ax.plot(h.epoca,h.loss_validacion_interna,lw=1,label=f'Fold {f}')
        ax.set_title(name);ax.set(xlabel='Época',ylabel='BCE validación interna')
    axes.flat[0].legend(fontsize=7);finish(fig,'05_convergencia_mlp.png')
    f07=summary.loc[summary.id.isin(['MLP_S','MLP_S_F07','MLP_S_F07_replace',
                                   'ENS_ORIGINAL_XGBP_06','ENS_MLP_S_F07','ENS_MLP_S_F07_replace'])]
    fig,axes=plt.subplots(1,3,figsize=(17,4),sharey=True)
    for ax,metric in zip(axes,['auc_cv_media','log_loss_oof','brier_oof']):
        ax.scatter(f07[metric],range(len(f07)),s=35)
        ax.set_yticks(range(len(f07)),f07.id,fontsize=8)
        ax.set_title(metric+(' (mayor mejor)' if metric=='auc_cv_media' else ' (menor mejor)'))
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.6f'))
        ax.grid(axis='x',alpha=.2)
    finish(fig,'06_f07_modalidades.png')
    best=summary.loc[summary.tipo.eq('ensemble')&~summary.es_referencia].sort_values('auc_cv_media',ascending=False).groupby('modelo_base').head(1)
    groups=['Nuevos','Medios','Antiguos','EDAD=80','Otras edades']
    grid=segments.loc[segments.id.isin(best.id)&segments.segmento.isin(groups)].pivot(index='segmento',columns='id',values='delta_auc_vs_global').reindex(groups)
    fig,ax=plt.subplots(figsize=(12,5));v=max(float(np.nanmax(np.abs(grid.to_numpy()))),1e-6)
    im=ax.imshow(grid,vmin=-v,vmax=v,cmap='RdBu');ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=25,ha='right');ax.set_yticks(range(5),groups)
    for i in range(len(grid)):
        for j in range(len(grid.columns)):ax.text(j,i,f'{grid.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8,color='white' if abs(grid.iloc[i,j])>.55*v else 'black')
    ax.set_title('Mejor ensemble por modelo: delta AUC por población frente al global 85/15');fig.colorbar(im,ax=ax);finish(fig,'07_poblaciones_destacadas.png')
    fig,ax=plt.subplots(figsize=(11,6))
    for m in MODELS:
        s=summary.loc[summary.tipo.eq('individual')&summary.modelo_base.eq(m)&~summary.es_referencia]
        ax.scatter(s.segundos_ajuste_nuevo,s.delta_auc_vs_referencia,label=m)
        for r in s.itertuples():
            if abs(r.delta_auc_vs_referencia)>=.0005:
                ax.annotate(r.familia+('_replace' if r.modo=='replace' else ''),(r.segundos_ajuste_nuevo,r.delta_auc_vs_referencia),fontsize=7)
    ax.axhline(0,color='gray');ax.set(xlabel='Segundos de ajuste nuevo, cinco folds',ylabel='Delta AUC individual',title='Costo incremental y ganancia; selección interna incluida en MLP');ax.legend();finish(fig,'08_costo_mejora.png')


def verify_analysis(out, reload_models=False):
    out=Path(out);m=load_json(out/'manifiesto_entrenamiento.json');a=load_json(out/'manifiesto_analisis.json')
    assert m['status']==a['status']=='complete'
    assert digest(out/'manifiesto_entrenamiento.json')==a['training_manifest_sha256']
    for name,expected in m['sources'].items():assert digest(ROOT/name)==expected,name
    for name,expected in {**m['code_hashes'],**a['code_hashes']}.items():assert digest(ROOT/name)==expected,name
    for name,expected in {**m['artifact_hashes'],**a['artifact_hashes']}.items():assert digest(out/name)==expected,name
    nb=load_json(PHASE/'notebooks/02_screening_features.ipynb')
    nb_source=json.dumps([(c['cell_type'],c['source']) for c in nb['cells']],ensure_ascii=False).encode('utf-8')
    assert sha256(nb_source).hexdigest()==a['notebook_source_sha256']
    data,assignment,folds,inner,baselines,_,_,_=read_context()
    states=np.load(out/'particiones.npz');specs=specifications();checks=[]
    for spec in specs:
        frame=transform_features(data,FeatureConfig((spec['familia'],),spec['modo'])) if reload_models else None
        for f,(fit,valid) in enumerate(folds,1):
            folder=out/'modelos'/spec['id']/f'fold_{f}';r=validate_receipt(folder,'resultado.json',m['context_token'])
            np.testing.assert_array_equal(states[f'fold_{f}_fit'],fit);np.testing.assert_array_equal(states[f'fold_{f}_validation'],valid)
            assert not np.intersect1d(fit,valid).size
            saved=np.load(folder/'predicciones.npz');np.testing.assert_array_equal(saved['row_index'],valid)
            np.testing.assert_array_equal(saved['ID'],data.ID.iloc[valid]);np.testing.assert_array_equal(saved['RECARGA'],data.RECARGA.iloc[valid])
            assert r['fit_index_sha256']==index_hash(fit) and r['valid_index_sha256']==index_hash(valid)
            if spec['modelo_base']=='MLP_S':
                select=validate_receipt(folder,'seleccion.json',m['context_token'])
                ia,ib=inner[f];assert not np.intersect1d(ia,ib).size and not np.intersect1d(np.r_[ia,ib],valid).size
                np.testing.assert_array_equal(states[f'fold_{f}_inner_fit'],ia);np.testing.assert_array_equal(states[f'fold_{f}_inner_validation'],ib)
                hist=pd.read_csv(folder/'historial_interno.csv')
                epoch=int(hist.loc[hist.loss_validacion_interna.idxmin(),'epoca'])
                assert epoch==select['epocas_seleccionadas']==r['metrics']['epocas_seleccionadas']
                # Medias de StandardScaler contra el entrenamiento elegible, nunca validación.
                if reload_models:
                    for file,index in [('preprocesador_interno.joblib',ia),('preprocesador.joblib',fit)]:
                        pipeline=joblib.load(folder/file)
                        np.testing.assert_allclose(pipeline.steps[-1][1].mean_,frame.iloc[index].to_numpy(dtype=float).mean(axis=0),rtol=1e-12,atol=1e-9)
            if reload_models:
                p=predict_saved(folder,frame.iloc[valid]) if spec['modelo_base']=='MLP_S' else probability(joblib.load(folder/'modelo.joblib'),frame.iloc[valid])
                maximum=float(np.max(np.abs(p-saved['probabilidad'])))
                np.testing.assert_allclose(p,saved['probabilidad'],atol=1e-7 if spec['modelo_base']=='MLP_S' else 1e-12,rtol=0)
            else: maximum=r['metrics']['recarga_modelo_max_diferencia']
            checks.append({'id':spec['id'],'fold':f,'max_difference':maximum,'reload_now':reload_models,'status':'PASS'})
    oof=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    ensembles=pd.read_csv(out/'predicciones_ensembles.csv',float_precision='round_trip')
    for col in ['row_index','ID','RECARGA','fold']:np.testing.assert_array_equal(oof[col],ensembles[col])
    for spec in specs:
        expected=.85*oof.XGBP_06+.15*oof[spec['id']] if spec['modelo_base']=='MLP_S' else .85*oof[spec['id']]+.15*oof.MLP_S
        np.testing.assert_allclose(expected,ensembles['ENS_'+spec['id']],atol=1e-15,rtol=0)
    summary=pd.read_csv(out/'comparacion_general.csv')
    for name,p in {**{c:oof[c].to_numpy() for c in [*MODELS,*[s['id'] for s in specs]]},
                   **{c:ensembles[c].to_numpy() for c in ensembles.columns[6:]}}.items():
        agg,_=all_scores(data,assignment,p);row=summary.set_index('id').loc[name]
        for metric,value in agg.items():assert np.isclose(value,row[metric],atol=1e-12,rtol=0),(name,metric)
    return pd.DataFrame(checks)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--verify',action='store_true');parser.add_argument('--reload-models',action='store_true')
    args=parser.parse_args()
    if args.verify:
        checks=verify_analysis(args.run,args.reload_models)
        if args.reload_models:
            checks.to_csv(args.run/'metricas_reproduccion.csv',index=False)
            manifest=load_json(args.run/'manifiesto_analisis.json')
            manifest['artifact_hashes']['metricas_reproduccion.csv']=digest(args.run/'metricas_reproduccion.csv')
            save_json(args.run/'manifiesto_analisis.json',manifest)
        print(json.dumps({'status':'PASS','checks':len(checks),'max_difference':float(checks.max_difference.max()),'reload_models':args.reload_models}),flush=True)
    else:build_analysis(args.run)
