"""Comparaciones OOF pareadas, diagnósticos y auditoría; sin tuning adicional."""
from hashlib import sha256
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd

from reoptimizacion import (ROOT,PHASE,FE,META,BASELINES,GLOBAL,PROVISIONAL,MAXIMUM,
    specifications,read_inputs,load_json,save_json,digest,relative,validate_receipt,
    index_hash,probability,neural_runtime,transform_features,FeatureConfig,score)
from diagnostico_features import populations
from metricas_oof import metricas_segmento,descomponer_auc


def notebook_hash():
    n=load_json(PHASE/'notebooks/01_reoptimizacion_finalistas.ipynb')
    return sha256(json.dumps([(c['cell_type'],c['source']) for c in n['cells']],ensure_ascii=False).encode()).hexdigest()


def ensemble_specs():
    result=[]
    for spec in specifications():
        if spec['modelo_base']=='MLP_S':
            pairs=[(b,spec['id'],b,spec['referencia']) for b in ['CAT_07_F06','CAT_F04_F06']]
        else:pairs=[(spec['id'],n,spec['referencia'],n) for n in ['MLP_S_F07','MLPS_F03_F07']]
        for booster,neuron,old_booster,old_neuron in pairs:
            result.append({'id':f'ENS__{booster}__{neuron}','booster':booster,'neurona':neuron,
                'componente_reoptimizado':spec['id'],'modelo_base':spec['modelo_base'],
                'booster_referencia':old_booster,'neurona_referencia':old_neuron,
                'referencia':f'REF__{old_booster}__{old_neuron}'})
    assert len(result)==46 and len({r['id'] for r in result})==46
    new={s['id'] for s in specifications()}
    assert all((r['booster'] in new)+(r['neurona'] in new)==1 for r in result)
    return result


def contrast(cache,name,ref):
    a,af=cache[name];b,bf=cache[ref]
    assert [r['fold'] for r in af]==[r['fold'] for r in bf]==[1,2,3,4,5]
    delta=np.array([r['roc_auc']-s['roc_auc'] for r,s in zip(af,bf)])
    return {'delta_auc_cv':float(delta.mean()),'folds_mejora':int((delta>0).sum()),
        'delta_log_loss':a['log_loss_oof']-b['log_loss_oof'],'delta_brier':a['brier_oof']-b['brier_oof'],
        'prometedora_descriptiva':bool(delta.mean()>.00005 and (delta>0).sum()>=4)},[
        {'id':name,'referencia':ref,'fold':f+1,'delta_auc':float(v)} for f,v in enumerate(delta)]


def aligned(out,data,assignment):
    df=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    assert len(df)==len(data)==117043 and df.ID.is_unique
    for col in ['ID','RECARGA','EDAD','ANTIG']:np.testing.assert_array_equal(df[col],data[col])
    np.testing.assert_array_equal(df.row_index,np.arange(len(data)));np.testing.assert_array_equal(df.fold,assignment)
    return df


def analyze(out):
    out=Path(out);m=load_json(out/'manifiesto_entrenamiento.json');assert m['status']=='complete'
    for name,h in m['artifact_hashes'].items():assert digest(out/name)==h,name
    data,assignment,_,_,_,sources,probs=read_inputs();assert sources==m['sources']
    new=aligned(out,data,assignment);specs=specifications();es=ensemble_specs();config=load_json(out/'configuraciones.json')
    probs.update({s['id']:new[s['id']].to_numpy(dtype=np.float64) for s in specs})
    cache={k:score(data,p) for k,p in probs.items()}
    for s in es:
        ref=s['referencia']
        if ref not in probs:
            probs[ref]=.85*probs[s['booster_referencia']]+.15*probs[s['neurona_referencia']]
            cache[ref]=score(data,probs[ref])
        probs[s['id']]=.85*probs[s['booster']]+.15*probs[s['neurona']]
        cache[s['id']]=score(data,probs[s['id']])
    training=[];warnings=[];histories=[]
    for s in specs:
        for f in range(1,6):
            folder=out/'modelos'/s['id']/f'fold_{f}'
            r=validate_receipt(folder,'resultado.json',m['context_token'])['metrics']
            training.append({k:v for k,v in r.items() if k!='warnings'})
            warnings.extend({'id':s['id'],'fold':f,**w} for w in r['warnings'])
            if s['modelo_base']=='MLP_S':
                for file,stage in [('historial_interno.csv','seleccion_interna'),('historial_reajuste.csv','reajuste_externo')]:
                    h=pd.read_csv(folder/file);h['id']=s['id'];h['etapa']=stage;histories.append(h)
    training=pd.DataFrame(training);history=pd.concat(histories,ignore_index=True)
    individual=[];ensembles=[];deltas=[];foldrows=[]
    for s in specs:
        name=s['id'];ref=s['referencia'];c,d=contrast(cache,name,ref);t=training.loc[training.id.eq(name)]
        individual.append({'id':name,'modelo_base':s['modelo_base'],'familias':'+'.join(s['families']),
            'referencia':ref,'modificacion':json.dumps(s['change'],sort_keys=True),**cache[name][0],**c,
            'auc_cv_referencia':cache[ref][0]['auc_cv_media'],'auc_ajuste_media':float(t.auc_ajuste.mean()),
            'brecha_auc_media':float(t.brecha_auc.mean()),'n_predictores':len(s['features']),
            'segundos_ajuste':float(t.segundos_ajuste.sum()),'segundos_prediccion':float(t.segundos_prediccion.sum()),
            'segundos_totales_folds':float(t.segundos_totales.sum()),
            'epocas_por_fold':','.join(str(int(v)) for v in t.epocas_seleccionadas) if s['modelo_base']=='MLP_S' else '',
            'folds_limite_epocas':int(t.limite_epocas_alcanzado.fillna(False).sum()) if s['modelo_base']=='MLP_S' else 0})
        deltas.extend({**v,'tipo':'individual','tipo_referencia':'mismas_features'} for v in d)
    for s in es:
        name=s['id'];c,d=contrast(cache,name,s['referencia'])
        row={**s,**cache[name][0],**c,'auc_cv_referencia':cache[s['referencia']][0]['auc_cv_media']}
        deltas.extend({**v,'tipo':'ensemble','tipo_referencia':'equivalente_congelado'} for v in d)
        for role,ref in [('global',GLOBAL),('provisional',PROVISIONAL),('maximo_historico',MAXIMUM)]:
            c,d=contrast(cache,name,ref);row['delta_auc_vs_'+role]=c['delta_auc_cv'];row['folds_mejora_'+role]=c['folds_mejora']
            deltas.extend({**v,'tipo':'ensemble','tipo_referencia':role} for v in d)
        ensembles.append(row)
    individual=pd.DataFrame(individual).sort_values(['auc_cv_media','log_loss_oof','brier_oof','id'],ascending=[False,True,True,True])
    ensembles=pd.DataFrame(ensembles).sort_values(['auc_cv_media','log_loss_oof','brier_oof','id'],ascending=[False,True,True,True])
    for frame in [individual,ensembles]:frame['ranking']=np.arange(1,len(frame)+1)
    for name,(_,folds) in cache.items():foldrows.extend({'id':name,**r} for r in folds)
    references=pd.DataFrame([{'id':n,'tipo':'individual' if n in BASELINES else 'ensemble_o_referencia',**cache[n][0]}
        for n in cache if n not in {s['id'] for s in specs+es}])
    featured=list(dict.fromkeys([*individual.groupby('referencia').head(1).id,
        *ensembles.head(3).id,*ensembles.groupby('modelo_base').head(1).id,*BASELINES,PROVISIONAL,MAXIMUM,GLOBAL]))
    segments=[];decs=[];pairs=[];masks=populations(data)
    peak=np.isclose(data.SEGUNDOS_TRAFICO_ANTERIOR,28938.672875,atol=1e-6,rtol=0)
    masks.update({'Pico llamadas anteriores':peak,'Fuera del pico':~peak})
    ref_map={s['id']:s['referencia'] for s in specs+es}
    for name in featured:
        ref=ref_map.get(name,PROVISIONAL)
        for group,mask in masks.items():
            def local(p):return metricas_segmento(pd.DataFrame({'RECARGA':data.RECARGA.to_numpy()[mask],'probabilidad':p[mask]}),group)
            r=local(probs[name]);rr=local(probs[ref])
            segments.append({'id':name,'segmento':group,'referencia':ref,
                **{k:r[k] for k in ['n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','estado']},
                'delta_auc_vs_equivalente':r['roc_auc']-rr['roc_auc']})
    for name in list(dict.fromkeys([*ensembles.head(3).id,PROVISIONAL,MAXIMUM])):
        frame=data[['RECARGA','EDAD','ANTIG']].copy();frame['probabilidad']=probs[name]
        frame['antig_grupo']=np.select([data.ANTIG.le(3),data.ANTIG.le(12)],['Nuevos','Medios'],default='Antiguos')
        frame['edad_grupo']=np.where(data.EDAD.eq(80),'EDAD=80','Otras edades');frame['cruce']=frame.edad_grupo+' | '+frame.antig_grupo
        for col,dim in [('antig_grupo','Antigüedad'),('edad_grupo','Edad'),('cruce','Edad × antigüedad')]:
            pair,dec=descomponer_auc(frame,col,dim);pair['id']=name;dec['id']=name;pairs.append(pair);decs.append(dec)
    tables={'comparacion_general':individual,'metricas_ensembles':ensembles,'metricas_referencias':references,
        'metricas_por_fold':pd.DataFrame(foldrows),'metricas_deltas_por_fold':pd.DataFrame(deltas),
        'metricas_entrenamiento':training,'metricas_por_segmento':pd.DataFrame(segments),
        'metricas_descomposicion_auc':pd.concat(decs,ignore_index=True),'metricas_pares_auc':pd.concat(pairs,ignore_index=True),
        'metricas_advertencias':pd.DataFrame(warnings,columns=['id','fold','tipo','mensaje'])}
    for name,df in tables.items():df.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    history.to_csv(out/'historiales_neuronales.csv',index=False)
    saved=new[META].copy()
    for s in es:saved[s['id']]=probs[s['id']]
    saved.to_csv(out/'predicciones_ensembles.csv',index=False,float_format='%.17g')
    frozen=new[META].copy()
    for name in references.id:frozen[name]=probs[name]
    frozen.to_csv(out/'predicciones_referencias.csv',index=False,float_format='%.17g')
    plots(out,individual,ensembles,pd.DataFrame(deltas),pd.DataFrame(segments),history)
    for name,h in sources.items():assert digest(ROOT/name)==h,name
    a={'status':'complete','training_manifest_sha256':digest(out/'manifiesto_entrenamiento.json'),
        'notebook_source_sha256':notebook_hash(),'new_configurations':23,'new_ensembles':46,'featured':featured,
        'best_individual_observed':individual.iloc[0].id,'best_ensemble_observed':ensembles.iloc[0].id,
        'independent_generalization_evaluation':False,'simultaneous_retuned_components':False,
        'weights_optimized':False,'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in
            [*sorted(out.glob('*.csv')),*sorted((out/'graficos').glob('*.png'))] if p.name not in m['artifact_hashes']}}
    save_json(out/'manifiesto_analisis.json',a);verify(out,reload_models=True)


def plots(out,individual,ensembles,deltas,segments,history):
    folder=out/'graficos';folder.mkdir(exist_ok=True)
    def finish(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=140,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    for (ref,rows),ax in zip(individual.groupby('referencia'),axes.flat):
        ax.scatter(rows.auc_cv_media,range(len(rows)));ax.axvline(rows.auc_cv_referencia.iloc[0],color='gray',ls='--')
        ax.set_yticks(range(len(rows)),rows.id,fontsize=8);ax.set_title(ref);ax.xaxis.set_major_locator(MaxNLocator(3));ax.xaxis.set_major_formatter(FormatStrFormatter('%.6f'))
    finish(fig,'01_individuales.png')
    fig,ax=plt.subplots(figsize=(16,6))
    for i,name in enumerate(individual.id):ax.scatter(np.full(5,i),deltas.loc[deltas.id.eq(name)&deltas.tipo.eq('individual'),'delta_auc'],s=15)
    ax.axhline(0,color='gray');ax.set_xticks(range(len(individual)),individual.id,rotation=70,ha='right',fontsize=7);ax.set_ylabel('Delta AUC por fold vs mismas features');finish(fig,'02_deltas_folds.png')
    fig,ax=plt.subplots(figsize=(17,12));rows=ensembles.sort_values('delta_auc_cv')
    ax.barh(range(len(rows)),rows.delta_auc_cv,color=np.where(rows.prometedora_descriptiva,'#bd5632','#397ca5'))
    ax.axvline(0,color='gray');ax.axvline(.00005,color='gray',ls=':');ax.set_yticks(range(len(rows)),rows.id,fontsize=6)
    ax.set_xlabel('Delta AUC CV vs mezcla equivalente; naranja: >0.00005 y ≥4 folds (descriptivo)');finish(fig,'03_aporte_ensemble.png')
    fig,axes=plt.subplots(2,3,figsize=(16,9))
    for (name,rows),ax in zip(history.loc[history.etapa.eq('seleccion_interna')].groupby('id'),axes.flat):
        for f,h in rows.groupby('fold'):ax.plot(h.epoca,h.loss_validacion_interna,label=str(f),lw=1)
        ax.set_title(name);ax.set(xlabel='Época',ylabel='BCE interna')
    axes.flat[0].legend(title='Fold',fontsize=7);finish(fig,'04_convergencia.png')
    names=ensembles.head(3).id.tolist();groups=['Nuevos','Medios','Antiguos','EDAD=80','Otras edades','Pico llamadas anteriores','Fuera del pico']
    grid=segments.loc[segments.id.isin(names)].pivot(index='segmento',columns='id',values='delta_auc_vs_equivalente').reindex(groups)
    fig,ax=plt.subplots(figsize=(14,6));v=max(float(np.nanmax(np.abs(grid.to_numpy()))),1e-6)
    im=ax.imshow(grid,aspect='auto',cmap='RdBu',vmin=-v,vmax=v);ax.set_yticks(range(len(grid)),grid.index);ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=20,ha='right',fontsize=7)
    for i in range(len(grid)):
        for j in range(len(grid.columns)):ax.text(j,i,f'{grid.iloc[i,j]:+.6f}',ha='center',va='center',fontsize=8)
    ax.set_title('Tres máximos: AUC OOF por segmento vs su equivalente congelado');fig.colorbar(im,ax=ax);finish(fig,'05_poblaciones.png')


def verify(out,reload_models=False):
    out=Path(out);m=load_json(out/'manifiesto_entrenamiento.json');a=load_json(out/'manifiesto_analisis.json')
    assert m['status']==a['status']=='complete' and a['new_configurations']==23 and a['new_ensembles']==46
    assert digest(out/'manifiesto_entrenamiento.json')==a['training_manifest_sha256']
    assert notebook_hash()==a['notebook_source_sha256']
    for name,h in {**m['sources'],**m['code_hashes']}.items():assert digest(ROOT/name)==h,name
    for name,h in {**m['artifact_hashes'],**a['artifact_hashes']}.items():assert digest(out/name)==h,name
    data,assignment,folds,inner,_,sources,probs=read_inputs();assert sources==m['sources']
    new=aligned(out,data,assignment);partitions=np.load(out/'particiones.npz');config=load_json(out/'configuraciones.json')
    checks=[];matrices={}
    for s in specifications():
        key=tuple(s['families'])
        if reload_models and key not in matrices:matrices[key]=transform_features(data,FeatureConfig(key,'add'))
        frame=matrices.get(key);parameters=config['specs'][s['id']]['parameters']
        module=neural_runtime(parameters) if reload_models and s['modelo_base']=='MLP_S' else None
        for f,(fit,valid) in enumerate(folds,1):
            folder=out/'modelos'/s['id']/f'fold_{f}';r=validate_receipt(folder,'resultado.json',m['context_token'])
            assert load_json(folder/'parametros_solicitados.json')==parameters
            assert not np.intersect1d(fit,valid).size
            assert r['fit_index_sha256']==index_hash(fit) and r['valid_index_sha256']==index_hash(valid)
            for key,ix in [('fit',fit),('validation',valid)]:np.testing.assert_array_equal(partitions[f'fold_{f}_{key}'],ix)
            z=np.load(folder/'predicciones.npz')
            for col,expected in [('row_index',valid),('ID',data.ID.iloc[valid]),('RECARGA',data.RECARGA.iloc[valid]),('fold',np.full(len(valid),f))]:np.testing.assert_array_equal(z[col],expected)
            np.testing.assert_array_equal(z['probabilidad'],new[s['id']].to_numpy()[valid])
            if s['modelo_base']=='MLP_S':
                sr=validate_receipt(folder,'seleccion.json',m['context_token']);ia,ib=inner[f]
                assert not np.intersect1d(ia,ib).size and not np.intersect1d(np.r_[ia,ib],valid).size
                np.testing.assert_array_equal(np.sort(np.r_[ia,ib]),fit)
                for key,ix in [('fit',ia),('validation',ib)]:np.testing.assert_array_equal(partitions[f'fold_{f}_inner_{key}'],ix)
                assert sr['inner_fit_sha256']==index_hash(ia) and sr['inner_validation_sha256']==index_hash(ib)
                h=pd.read_csv(folder/'historial_interno.csv');epoch=int(h.loc[h.loss_validacion_interna.idxmin(),'epoca'])
                assert epoch==sr['epocas_seleccionadas']==r['metrics']['epocas_seleccionadas']
                assert len(h)<=parameters['max_epochs'] and sr['limite_epocas_alcanzado']==(len(h)==parameters['max_epochs'])
                if reload_models:
                    for filename,ix in [('preprocesador_interno.joblib',ia),('preprocesador.joblib',fit)]:
                        pipe=joblib.load(folder/filename)
                        np.testing.assert_allclose(pipe.steps[-1][1].mean_,frame.iloc[ix].to_numpy(dtype=float).mean(axis=0),atol=1e-9,rtol=1e-12)
            diff=r['metrics']['recarga_modelo_max_diferencia']
            if reload_models:
                pv=module.predict_saved(folder,frame.iloc[valid]) if module else probability(joblib.load(folder/'modelo.joblib'),frame.iloc[valid])
                diff=float(np.max(np.abs(pv-z['probabilidad'])));np.testing.assert_allclose(pv,z['probabilidad'],atol=1e-7,rtol=0)
            checks.append({'id':s['id'],'fold':f,'status':'PASS','max_difference':diff,'reload_now':reload_models})
    assert len(checks)==115
    individual=pd.read_csv(out/'comparacion_general.csv').set_index('id');ens=pd.read_csv(out/'metricas_ensembles.csv').set_index('id')
    saved=pd.read_csv(out/'predicciones_ensembles.csv',float_precision='round_trip')
    for col in META:np.testing.assert_array_equal(saved[col],new[col])
    probs.update({s['id']:new[s['id']].to_numpy() for s in specifications()})
    cache={}
    for s in specifications():
        cache[s['id']]=score(data,probs[s['id']]);cache[s['referencia']]=score(data,probs[s['referencia']])
        for k,v in cache[s['id']][0].items():assert np.isclose(individual.loc[s['id'],k],v,atol=1e-12,rtol=0)
        c,_=contrast(cache,s['id'],s['referencia'])
        for k,v in c.items():assert np.isclose(individual.loc[s['id'],k],v,atol=1e-12,rtol=0)
    for s in ensemble_specs():
        p=.85*probs[s['booster']]+.15*probs[s['neurona']];np.testing.assert_allclose(saved[s['id']],p,atol=1e-15,rtol=0)
        metrics=score(data,p)
        for k,v in metrics[0].items():assert np.isclose(ens.loc[s['id'],k],v,atol=1e-12,rtol=0)
        ref=s['referencia'];cache[ref]=score(data,.85*probs[s['booster_referencia']]+.15*probs[s['neurona_referencia']]);cache[s['id']]=metrics
        c,_=contrast(cache,s['id'],ref)
        for k,v in c.items():assert np.isclose(ens.loc[s['id'],k],v,atol=1e-12,rtol=0)
    result=pd.DataFrame(checks)
    if reload_models:
        result.to_csv(out/'metricas_reproduccion.csv',index=False)
        a['artifact_hashes']['metricas_reproduccion.csv']=digest(out/'metricas_reproduccion.csv');save_json(out/'manifiesto_analisis.json',a)
    return result
