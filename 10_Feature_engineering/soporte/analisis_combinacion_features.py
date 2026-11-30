"""Evaluación de seis combinaciones y 33 ensembles; sin ajustes adicionales."""
from hashlib import sha256
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
import numpy as np
import pandas as pd

from combinacion_features import (ROOT,PHASE,SCREEN,BLEND,GLOBAL,PROVISIONAL,MAXIMUM,BEST,SPECS,
    read_inputs,load_json,save_json,digest,relative,validate_receipt,index_hash)
from blending_componentes import BOOSTERS,NEURONS,score
from diagnostico_features import populations
from feature_engineering import FeatureConfig,transform_features
from screening_features import probability,predict_saved
from metricas_oof import metricas_segmento,descomponer_auc

NEW_TREES=[s['id'] for s in SPECS if s['modelo_base']!='MLP_S']
NEW_NETS=[s['id'] for s in SPECS if s['modelo_base']=='MLP_S']
BASE={s['id']:s['modelo_base'] for s in SPECS}
AGG=['auc_cv_media','auc_cv_std','auc_cv_min','auc_cv_max','auc_oof_agrupado','log_loss_oof','brier_oof']


def ensemble_specs():
    rows=[]
    for group,trees,nets in [('A',NEW_TREES,['MLP_S_F07','MLP_S_F07_replace']),('B',BOOSTERS,NEW_NETS),('C',NEW_TREES,NEW_NETS)]:
        rows.extend({'id':f'E_{group}_{b}__{n}','grupo':group,'booster':b,'neurona':n,
                     'modelo_base':BASE[b] if b in BASE else b.rsplit('_F',1)[0]} for b in trees for n in nets)
    assert len(rows)==33 and len({r['id'] for r in rows})==33
    return rows


def notebook_hash():
    nb=load_json(PHASE/'notebooks/04_combinacion_features.ipynb')
    return sha256(json.dumps([(c['cell_type'],c['source']) for c in nb['cells']],ensure_ascii=False).encode()).hexdigest()


def contrast(cache,name,ref):
    d=np.array([a['roc_auc']-b['roc_auc'] for a,b in zip(cache[name][1],cache[ref][1])])
    return {'id':name,'referencia':ref,'delta_auc_cv':float(d.mean()),'folds_mejora':int((d>0).sum()),
            'delta_log_loss':cache[name][0]['log_loss_oof']-cache[ref][0]['log_loss_oof'],
            'delta_brier':cache[name][0]['brier_oof']-cache[ref][0]['brier_oof']},[
            {'id':name,'referencia':ref,'fold':k+1,'delta_auc':float(v)} for k,v in enumerate(d)]


def analyze(out):
    out=Path(out);m=load_json(out/'manifiesto_entrenamiento.json');assert m['status']=='complete'
    for name,expected in m['artifact_hashes'].items():assert digest(out/name)==expected,name
    data,assignment,_,_,_,sources,old,si,fi,old_ens,se,fe,old_history=read_inputs()
    assert sources==m['sources']
    new=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    for col in ['row_index','ID','RECARGA','EDAD','ANTIG','fold']:np.testing.assert_array_equal(new[col],old[col])
    old_ind=['XGBP_06','CAT_07','LGB_06','MLP_S',*BOOSTERS,'MLP_S_F03',*NEURONS]
    assert len(set(old_ind))==14
    probs={name:old[name].to_numpy(dtype=np.float64) for name in old_ind}
    probs.update({s['id']:new[s['id']].to_numpy(dtype=np.float64) for s in SPECS})
    cache={}
    def reuse(name,summary,folds):
        row=summary.set_index('id').loc[name]
        cache[name]=({k:float(row[k]) for k in AGG},folds.loc[folds.id.eq(name)].sort_values('fold')[['fold','roc_auc','log_loss','brier_score']].to_dict('records'))
    for name in old_ind:reuse(name,si,fi)
    for s in SPECS:cache[s['id']]=score(data,probs[s['id']])
    old_mix=[GLOBAL,*[f'BLEND_{b}__{n}' for b in BOOSTERS for n in NEURONS]]
    for name in old_mix:
        probs[name]=old_ens[name].to_numpy(dtype=np.float64);reuse(name,se,fe)
    es=ensemble_specs()
    for s in es:
        probs[s['id']]=.85*probs[s['booster']]+.15*probs[s['neurona']]
        cache[s['id']]=score(data,probs[s['id']])
    assert len(probs)==72 and all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in probs.values())
    training=[]
    for s in SPECS:
        for f in range(1,6):training.append(validate_receipt(out/'modelos'/s['id']/f'fold_{f}','resultado.json',m['context_token'])['metrics'])
    t=pd.DataFrame([{k:v for k,v in row.items() if k!='warnings'} for row in training])
    t.to_csv(out/'metricas_entrenamiento.csv',index=False)
    pd.DataFrame([{'id':r['id'],'fold':r['fold'],**w} for r in training for w in r['warnings']],columns=['id','fold','tipo','mensaje']).to_csv(out/'metricas_advertencias.csv',index=False)
    ind_rows=[];ind_contrasts=[];contrast_folds=[];all_folds=[]
    for name in [*old_ind,*[s['id'] for s in SPECS]]:
        is_new=name in BASE;base=BASE[name] if is_new else si.set_index('id').loc[name,'modelo_base']
        row={'id':name,'modelo_base':base,'nueva':is_new,**cache[name][0]}
        if is_new:
            tt=t.loc[t.id.eq(name)]
            row.update(auc_ajuste_media=float(tt.auc_ajuste.mean()),brecha_auc_media=float(tt.brecha_auc.mean()),
                segundos_ajuste=float(tt.segundos_ajuste.sum()),segundos_inferencia=float(tt.segundos_prediccion.sum()),
                n_predictores=int(tt.n_predictores.iloc[0]),epocas_por_fold=','.join(str(int(v)) for v in tt.epocas_seleccionadas) if base=='MLP_S' else '')
            spec=next(s for s in SPECS if s['id']==name)
            references=[('original',base),*[(f'individual_{f}',base+'_'+f) for f in spec['families']],('mejor_historica',BEST[base])]
            for role,ref in references:
                c,cf=contrast(cache,name,ref);c['tipo_referencia']=role;ind_contrasts.append(c)
                contrast_folds.extend({**v,'tipo_referencia':role,'tipo':'individual'} for v in cf)
        else:
            oldrow=si.set_index('id').loc[name]
            row.update(auc_ajuste_media=float(oldrow.auc_ajuste_media),brecha_auc_media=float(oldrow.brecha_auc_media),
                       n_predictores=int(oldrow.n_predictores),segundos_ajuste=0.0)
        ind_rows.append(row)
        all_folds.extend({'id':name,'tipo':'individual',**v} for v in cache[name][1])
    individual=pd.DataFrame(ind_rows)
    individual['ranking_modelo']=individual.groupby('modelo_base').auc_cv_media.rank(ascending=False,method='min').astype(int)
    lookup={(b,n):f'BLEND_{b}__{n}' for b in BOOSTERS for n in NEURONS}
    lookup.update({(s['booster'],s['neurona']):s['id'] for s in es})
    ens_rows=[];ens_contrasts=[]
    for s in es:
        name=s['id'];base=s['modelo_base']
        if s['grupo']=='A':equivalent=[lookup[(base+'_'+f,s['neurona'])] for f in ['F04','F06']]
        elif s['grupo']=='B':equivalent=[lookup[(s['booster'],n)] for n in NEURONS]
        else:equivalent=[lookup[(base+'_'+f,s['neurona'])] for f in ['F04','F06']]+[lookup[(s['booster'],n)] for n in ['MLP_S_F07','MLP_S_F07_replace']]
        best_equiv=max(equivalent,key=lambda n:cache[n][0]['auc_cv_media'])
        row={**s,**cache[name][0],'mejor_equivalente':best_equiv}
        for role,ref in [('global',GLOBAL),('provisional',PROVISIONAL),('maximo_previo',MAXIMUM),('mejor_equivalente',best_equiv)]:
            c,_=contrast(cache,name,ref);row['delta_auc_vs_'+role]=c['delta_auc_cv'];row['folds_mejora_'+role]=c['folds_mejora']
        for role,ref in [('global',GLOBAL),('provisional',PROVISIONAL),('maximo_previo',MAXIMUM),*[(f'equivalente_{i+1}',r) for i,r in enumerate(equivalent)]]:
            c,cf=contrast(cache,name,ref);c['tipo_referencia']=role;ens_contrasts.append(c)
            contrast_folds.extend({**v,'tipo_referencia':role,'tipo':'ensemble'} for v in cf)
        ens_rows.append(row);all_folds.extend({'id':name,'tipo':'ensemble',**v} for v in cache[name][1])
    ensembles=pd.DataFrame(ens_rows).sort_values(['auc_cv_media','log_loss_oof','brier_oof','id'],ascending=[False,True,True,True])
    ensembles['ranking']=np.arange(1,34)
    interaction=[];interaction_folds=[]
    for s in SPECS:
        if len(s['families'])!=2:continue
        base=s['modelo_base'];a,b=[base+'_'+f for f in s['families']]
        values=np.array([cache[s['id']][1][f]['roc_auc']-cache[a][1][f]['roc_auc']-cache[b][1][f]['roc_auc']+cache[base][1][f]['roc_auc'] for f in range(5)])
        value=float(values.mean());tol=load_json(out/'configuraciones.json')['interaction_tolerance']
        interaction.append({'id':s['id'],'familia_a':a,'familia_b':b,'original':base,'auc_ab':cache[s['id']][0]['auc_cv_media'],
            'auc_a':cache[a][0]['auc_cv_media'],'auc_b':cache[b][0]['auc_cv_media'],'auc_0':cache[base][0]['auc_cv_media'],
            'interaccion_auc_cv':value,'std_interaccion':float(values.std(ddof=1)),'folds_interaccion_positiva':int((values>0).sum()),
            'interaccion_auc_oof':cache[s['id']][0]['auc_oof_agrupado']-cache[a][0]['auc_oof_agrupado']-cache[b][0]['auc_oof_agrupado']+cache[base][0]['auc_oof_agrupado'],
            'lectura':'Superaditiva' if value>tol else 'Subaditiva' if value < -tol else 'Aproximadamente aditiva'})
        interaction_folds.extend({'id':s['id'],'fold':f+1,'interaccion_auc':float(v)} for f,v in enumerate(values))
    increments=[]
    for role,ref in [('aporte_F03_sobre_F06_F07','MLPS_F06_F07'),('aporte_F06_sobre_F03_F07','MLPS_F03_F07'),('diferencia_vs_F07','MLP_S_F07')]:
        c,cf=contrast(cache,'MLPS_F03_F06_F07',ref);c['contraste']=role;increments.append(c)
        contrast_folds.extend({**v,'tipo':'incremento_triple','tipo_referencia':role} for v in cf)
    selected_ind=individual.loc[individual.nueva].sort_values('auc_cv_media',ascending=False).groupby('modelo_base').head(1).id.tolist()
    selected_ens=list(dict.fromkeys([*ensembles.head(3).id,*ensembles.groupby('modelo_base').head(1).id]))
    featured=list(dict.fromkeys([*selected_ind,*selected_ens,*BEST.values(),GLOBAL,PROVISIONAL,MAXIMUM]))
    masks=populations(data);peak=np.isclose(data.SEGUNDOS_TRAFICO_ANTERIOR,28938.672875,atol=1e-6,rtol=0)
    masks.update({'Pico llamadas anteriores':peak,'Fuera del pico':~peak})
    segments=[];decs=[];pairs=[]
    for name in featured:
        for group,mask in masks.items():
            def local(p):return metricas_segmento(pd.DataFrame({'RECARGA':data.RECARGA.to_numpy()[mask],'probabilidad':p[mask]}),group)
            r=local(probs[name]);ref=local(probs[PROVISIONAL])
            segments.append({'id':name,'segmento':group,**{k:r[k] for k in ['n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','estado']},'delta_auc_vs_provisional':r['roc_auc']-ref['roc_auc']})
        frame=data[['RECARGA','EDAD','ANTIG']].copy();frame['probabilidad']=probs[name]
        frame['edad_grupo']=np.where(data.EDAD.eq(80),'EDAD=80','Otras edades')
        frame['antig_grupo']=np.select([data.ANTIG.le(3),data.ANTIG.le(12)],['Nuevos','Medios'],default='Antiguos')
        frame['cruce']=frame.edad_grupo+' | '+frame.antig_grupo
        for column,dimension in [('edad_grupo','Edad'),('antig_grupo','Antigüedad'),('cruce','Edad × antigüedad')]:
            pair,dec=descomponer_auc(frame,column,dimension);pair['id']=name;dec['id']=name;pairs.append(pair);decs.append(dec)
    histories=[old_history.loc[old_history.id.eq('MLP_S_F07')]]
    for n in NEW_NETS:
        for f in range(1,6):
            for file,stage in [('historial_interno.csv','seleccion_interna'),('historial_reajuste.csv','reajuste_externo')]:
                h=pd.read_csv(out/'modelos'/n/f'fold_{f}'/file);h['id']=n;h['etapa']=stage;histories.append(h)
    history=pd.concat(histories,ignore_index=True);history.to_csv(out/'historiales_neuronales.csv',index=False)
    tables={'metricas_ranking_individual':individual,'comparacion_general':ensembles,
        'metricas_referencias_ensembles':se.loc[se.id.isin(old_mix)],
        'metricas_referencias_ensembles_por_fold':fe.loc[fe.id.isin(old_mix)],
        'metricas_contrastes_individuales':pd.DataFrame(ind_contrasts),'metricas_contrastes_ensembles':pd.DataFrame(ens_contrasts),
        'metricas_deltas_por_fold':pd.DataFrame(contrast_folds),'metricas_por_fold':pd.DataFrame(all_folds),
        'metricas_interacciones':pd.DataFrame(interaction),'metricas_interacciones_por_fold':pd.DataFrame(interaction_folds),
        'metricas_incrementos_triple':pd.DataFrame(increments),'metricas_por_segmento':pd.DataFrame(segments),
        'metricas_descomposicion_auc':pd.concat(decs,ignore_index=True),'metricas_pares_auc':pd.concat(pairs,ignore_index=True)}
    for name,frame in tables.items():frame.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    saved=old[['row_index','ID','RECARGA','EDAD','ANTIG','fold']].copy()
    for s in es:saved[s['id']]=probs[s['id']]
    saved.to_csv(out/'predicciones_ensembles.csv',index=False,float_format='%.17g')
    plot_results(out,individual,ensembles,pd.DataFrame(contrast_folds),pd.DataFrame(interaction),pd.DataFrame(increments),pd.DataFrame(segments),history,selected_ens)
    for name,expected in sources.items():assert digest(ROOT/name)==expected,name
    manifest={'status':'complete','training_manifest_sha256':digest(out/'manifiesto_entrenamiento.json'),
        'new_individual_configurations':6,'new_ensembles':33,'groups':{'A':6,'B':18,'C':9},
        'featured':featured,'selected_ensembles':selected_ens,'best_observed':ensembles.iloc[0].id,
        'third_order_interaction_identifiable':False,'missing_factorial_configuration':'MLP_S F03+F06 (no autorizada)',
        'independent_generalization_evaluation':False,'weight_optimization':False,
        'code_hashes':{relative(p):digest(p) for p in [Path(__file__),PHASE/'soporte/blending_componentes.py',ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']},
        'notebook_source_sha256':notebook_hash(),
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in sorted(out.glob('*.csv')) if p.name not in m['artifact_hashes']}}
    manifest['artifact_hashes'].update({p.relative_to(out).as_posix():digest(p) for p in sorted((out/'graficos').glob('*.png'))})
    save_json(out/'manifiesto_analisis.json',manifest)
    verify(out,reload_models=True)


def plot_results(out,individual,ensembles,deltas,interaction,increments,segments,history,selected):
    directory=out/'graficos';directory.mkdir(exist_ok=True)
    def finish(fig,name):fig.tight_layout();fig.savefig(directory/name,dpi=140,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for base,ax in zip(BEST,axes.flat):
        rows=individual.loc[individual.modelo_base.eq(base)].sort_values('auc_cv_media')
        ax.scatter(rows.auc_cv_media,range(len(rows)),c=np.where(rows.nueva,'#ba4b32','#286b98'))
        ax.set_yticks(range(len(rows)),rows.id,fontsize=8);ax.set_title(base);ax.set_xlabel('AUC CV medio; naranja = combinación nueva')
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.6f'))
    finish(fig,'01_individuales.png')
    target=deltas.loc[deltas.tipo_referencia.eq('mejor_historica')&deltas.tipo.eq('individual')]
    fig,ax=plt.subplots(figsize=(12,5))
    for i,name in enumerate([s['id'] for s in SPECS]):ax.scatter(np.full(5,i),target.loc[target.id.eq(name),'delta_auc'])
    ax.axhline(0,color='gray');ax.set_xticks(range(6),[s['id'] for s in SPECS],rotation=25,ha='right');ax.set_ylabel('Delta por fold vs mejor familia histórica');finish(fig,'02_deltas_folds.png')
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    axes[0].bar(range(len(interaction)),interaction.interaccion_auc_cv);axes[0].set_xticks(range(len(interaction)),interaction.id,rotation=40,ha='right');axes[0].set_title('Interacciones de dos familias; descriptivas')
    axes[1].bar(range(3),increments.delta_auc_cv);axes[1].set_xticks(range(3),increments.contraste,rotation=35,ha='right');axes[1].set_title('Incrementos del triple; no interacción de tercer orden')
    for ax in axes:ax.axhline(0,color='gray')
    finish(fig,'03_interacciones.png')
    order_b=[*NEW_TREES,*BOOSTERS];order_n=['MLP_S_F07','MLP_S_F07_replace',*NEW_NETS]
    grid=ensembles.pivot(index='booster',columns='neurona',values='auc_cv_media').reindex(index=order_b,columns=order_n)
    fig,ax=plt.subplots(figsize=(14,8));im=ax.imshow(grid,aspect='auto',cmap='viridis')
    ax.set_yticks(range(len(grid)),order_b);ax.set_xticks(range(len(order_n)),order_n,rotation=25,ha='right')
    for i in range(len(grid)):
        for j in range(len(order_n)):
            v=grid.iloc[i,j];ax.text(j,i,f'{v:.6f}' if np.isfinite(v) else '—',ha='center',va='center',fontsize=8,bbox={'facecolor':'white','alpha':.65,'edgecolor':'none'})
    ax.set_title('33 ensembles nuevos; — = no pertenece a esta matriz autorizada');fig.colorbar(im,ax=ax);finish(fig,'04_ensembles.png')
    fig,axes=plt.subplots(2,2,figsize=(14,9),sharex=True)
    for name,ax in zip(['MLP_S_F07',*NEW_NETS],axes.flat):
        for f in range(1,6):
            h=history.loc[history.id.eq(name)&history.fold.eq(f)&history.etapa.eq('seleccion_interna')]
            ax.plot(h.epoca,h.loss_validacion_interna,label=f'Fold {f}',lw=1)
        ax.set_title(name);ax.set(xlabel='Época',ylabel='BCE validación interna')
    axes.flat[0].legend(fontsize=7);finish(fig,'05_convergencia.png')
    groups=['Nuevos','Medios','Antiguos','EDAD=80','Otras edades','Pico llamadas anteriores','Fuera del pico']
    grid=segments.loc[segments.id.isin(selected)&segments.segmento.isin(groups)].pivot(index='segmento',columns='id',values='delta_auc_vs_provisional').reindex(groups)
    fig,ax=plt.subplots(figsize=(14,7));v=max(np.nanmax(np.abs(grid.to_numpy())),1e-6)
    im=ax.imshow(grid,aspect='auto',cmap='RdBu',vmin=-v,vmax=v);ax.set_yticks(range(len(groups)),groups);ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=30,ha='right',fontsize=8)
    for i in range(len(grid)):
        for j in range(len(grid.columns)):ax.text(j,i,f'{grid.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8,bbox={'facecolor':'white','alpha':.7,'edgecolor':'none'})
    ax.set_title('Finalistas: delta AUC agrupado vs referencia provisional');fig.colorbar(im,ax=ax);finish(fig,'06_poblaciones.png')


def verify(out,reload_models=False):
    out=Path(out);m=load_json(out/'manifiesto_entrenamiento.json');a=load_json(out/'manifiesto_analisis.json')
    assert m['status']==a['status']=='complete' and a['new_ensembles']==33
    assert digest(out/'manifiesto_entrenamiento.json')==a['training_manifest_sha256']
    for name,expected in {**m['sources'],**m['code_hashes'],**a['code_hashes']}.items():assert digest(ROOT/name)==expected,name
    for name,expected in {**m['artifact_hashes'],**a['artifact_hashes']}.items():assert digest(out/name)==expected,name
    assert notebook_hash()==a['notebook_source_sha256']
    data,assignment,folds,inner,_,_,old,_,_,_,_,_,_=read_inputs()
    partitions=np.load(out/'particiones.npz');oof=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    for col in ['row_index','ID','RECARGA','fold']:np.testing.assert_array_equal(oof[col],old[col])
    checks=[]
    for s in SPECS:
        frame=transform_features(data,FeatureConfig(tuple(s['families']),'add')) if reload_models else None
        for f,(fit,valid) in enumerate(folds,1):
            folder=out/'modelos'/s['id']/f'fold_{f}';r=validate_receipt(folder,'resultado.json',m['context_token'])
            np.testing.assert_array_equal(partitions[f'fold_{f}_fit'],fit);np.testing.assert_array_equal(partitions[f'fold_{f}_validation'],valid)
            assert not np.intersect1d(fit,valid).size and r['fit_index_sha256']==index_hash(fit) and r['valid_index_sha256']==index_hash(valid)
            z=np.load(folder/'predicciones.npz')
            for col,expected in [('row_index',valid),('ID',data.ID.iloc[valid]),('RECARGA',data.RECARGA.iloc[valid]),('fold',np.full(len(valid),f))]:np.testing.assert_array_equal(z[col],expected)
            np.testing.assert_array_equal(z['probabilidad'],oof[s['id']].to_numpy()[valid])
            if s['modelo_base']=='MLP_S':
                sr=validate_receipt(folder,'seleccion.json',m['context_token']);ia,ib=inner[f]
                np.testing.assert_array_equal(partitions[f'fold_{f}_inner_fit'],ia);np.testing.assert_array_equal(partitions[f'fold_{f}_inner_validation'],ib)
                assert not np.intersect1d(ia,ib).size and not np.intersect1d(np.r_[ia,ib],valid).size
                h=pd.read_csv(folder/'historial_interno.csv');epoch=int(h.loc[h.loss_validacion_interna.idxmin(),'epoca'])
                assert epoch==sr['epocas_seleccionadas']==r['metrics']['epocas_seleccionadas']
                if reload_models:
                    for file,ix in [('preprocesador_interno.joblib',ia),('preprocesador.joblib',fit)]:
                        pipeline=joblib.load(folder/file)
                        np.testing.assert_allclose(pipeline.steps[-1][1].mean_,frame.iloc[ix].to_numpy(dtype=float).mean(axis=0),rtol=1e-12,atol=1e-9)
            diff=r['metrics']['recarga_modelo_max_diferencia']
            if reload_models:
                p=predict_saved(folder,frame.iloc[valid]) if s['modelo_base']=='MLP_S' else probability(joblib.load(folder/'modelo.joblib'),frame.iloc[valid])
                diff=float(np.max(np.abs(p-z['probabilidad'])));np.testing.assert_allclose(p,z['probabilidad'],atol=1e-7,rtol=0)
            checks.append({'id':s['id'],'fold':f,'status':'PASS','max_difference':diff,'reload_now':reload_models})
    assert len(checks)==30
    summary=pd.read_csv(out/'comparacion_general.csv').set_index('id')
    ensembles=pd.read_csv(out/'predicciones_ensembles.csv',float_precision='round_trip')
    for col in ['row_index','ID','RECARGA','fold']:np.testing.assert_array_equal(ensembles[col],oof[col])
    individual=pd.read_csv(out/'metricas_ranking_individual.csv').set_index('id')
    for s in SPECS:
        metrics,_=score(data,oof[s['id']].to_numpy())
        for k,v in metrics.items():assert np.isclose(v,individual.loc[s['id'],k],atol=1e-12,rtol=0)
    for s in ensemble_specs():
        pb=oof[s['booster']] if s['booster'] in BASE else old[s['booster']]
        pn=oof[s['neurona']] if s['neurona'] in BASE else old[s['neurona']]
        np.testing.assert_allclose(ensembles[s['id']],.85*pb+.15*pn,atol=1e-15,rtol=0)
        metrics,_=score(data,ensembles[s['id']].to_numpy())
        for k,v in metrics.items():assert np.isclose(v,summary.loc[s['id'],k],atol=1e-12,rtol=0)
    inter=pd.read_csv(out/'metricas_interacciones.csv')
    assert len(inter)==5 and not a['third_order_interaction_identifiable']
    np.testing.assert_allclose(inter.interaccion_auc_cv,inter.auc_ab-inter.auc_a-inter.auc_b+inter.auc_0,atol=1e-14,rtol=0)
    result=pd.DataFrame(checks)
    if reload_models:
        result.to_csv(out/'metricas_reproduccion.csv',index=False)
        a['artifact_hashes']['metricas_reproduccion.csv']=digest(out/'metricas_reproduccion.csv');save_json(out/'manifiesto_analisis.json',a)
    return result
