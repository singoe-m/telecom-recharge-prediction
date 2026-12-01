"""Selección robusta, LOFO predefinido y auditoría de pesos; solo OOF."""
import json
from math import lcm
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
from ponderaciones import (PHASE,ROOT,KEYS,FAMILIES,ARCHITECTURES,REFERENCES,BASELINE_IDS,
    PRIMARY,PROTOCOL,F,point,key,pack,unpack,effective,transfer,load_inputs,load_json,save_json,
    digest,relative,notebook_hash,Book,score)
from diagnostico_features import populations
from metricas_oof import metricas_segmento,descomponer_auc


def contexts(book):
    unique={}
    for q in book.queries:unique[(q['arch'],q['key'])]=unpack(q['point'])
    return list(unique.values())


def stability(book,points):
    rows=[]
    for p in points:
        r=book.records[key(p)];neighbors=transfer(p,[F(1,100)])
        observed=[book.records[key(q)]['auc_cv_media'] for q in neighbors if key(q) in book.records]
        n=len(neighbors);coverage=len(observed)/n if n else 0
        rows.append({'id':r['id'],'arch':p['arch'],'key':key(p),'auc_cv_media':r['auc_cv_media'],
            'vecinos_posibles':n,'vecinos_evaluados':len(observed),'cobertura':coverage,
            'media_vecinos':float(np.mean(observed)) if observed else np.nan,
            'min_auc_vecinos':min(observed) if observed else np.nan,
            'max_caida_vecina':r['auc_cv_media']-min(observed) if observed else np.nan,
            'region_evaluable':coverage>=.75 and len(observed)>=min(6,n) and n>0,
            'peor_delta_fold':r['peor_delta_fold'],'folds_mejora':r['folds_mejora'],
            'log_loss_oof':r['log_loss_oof'],'brier_oof':r['brier_oof'],'n_componentes':r['n_componentes'],
            'simplicidad':lcm(*[v.denominator for v in [*p['outer'],*p['cat'],p['neural']]])})
    return pd.DataFrame(rows)


def choose(book,points,stab):
    best=book.best(points);maximum=book.records[key(best)]['auc_cv_media']
    eligible=stab.loc[stab.key.isin([key(p) for p in points])&stab.auc_cv_media.ge(maximum-.000025)&stab.region_evaluable].copy()
    note='Región competitiva con vecinos medidos; no equivalencia estadística.'
    if eligible.empty:
        eligible=stab.loc[stab.key.isin([key(p) for p in points])&stab.region_evaluable].copy()
        note='Sin región evaluable dentro de la banda: se conserva la mejor región con vecinos medidos fuera de ella; decisión provisional y brecha explícita.'
        assert not eligible.empty,'Sin vecindarios suficientes; revisar el diseño antes de recomendar un máximo aislado.'
    stable=eligible.sort_values(['media_vecinos','min_auc_vecinos','key'],ascending=[False,False,True]).iloc[0]
    shortlist=eligible.loc[eligible.media_vecinos.ge(stable.media_vecinos-.00001)]
    recommended=shortlist.sort_values(['peor_delta_fold','folds_mejora','log_loss_oof','brier_oof','simplicidad','n_componentes','key'],ascending=[False,False,True,True,True,True,True]).iloc[0]
    def recover(row):return next(p for p in points if key(p)==row['key'] and p['arch']==row['arch'])
    return recover(stable),recover(recommended),note


def lofo(book):
    # El conjunto A está fijado antes de observar etiquetas; jamás se usan B/C/D.
    pool={a:[unpack(p) for p in book.state['steps']['A_'+a]] for a in ARCHITECTURES}
    rows=[];pred=book.data.copy();summary=[]
    for arch in [*ARCHITECTURES,'Conjunta']:
        candidates=pool[arch] if arch!='Conjunta' else [p for ps in pool.values() for p in ps]
        p_oof=np.full(len(book.data),np.nan);auc=[]
        for f in range(1,6):
            def order(p):
                r=book.records[key(p)];fs=[v['roc_auc'] for v in r['folds'] if v['fold']!=f]
                return (-float(np.mean(fs)),r['n_componentes'],key(p),p['arch'])
            selected=min(candidates,key=order);r=book.records[key(selected)];ix=book.data.fold.eq(f).to_numpy()
            p_oof[ix]=book.probability(selected)[ix];value=r['folds'][f-1]['roc_auc'];auc.append(value)
            rows.append({'seleccion':arch,'fold_omitido':f,'arch_elegida':selected['arch'],'id':r['id'],
                'media_cuatro_folds':-order(selected)[0],'auc_fold_omitido':value,
                'delta_vs_historico':value-book.ref_auc[f-1],
                **{'w_'+k:float(v) for k,v in zip(FAMILIES,selected['outer'])},
                **{'efectivo_'+k:float(v) for k,v in zip(KEYS,effective(selected))}})
        pred['LOFO_'+arch]=p_oof;metrics,_=score(book.data,p_oof)
        summary.append({'seleccion':arch,**metrics,'delta_auc_vs_historico':float(np.mean(np.array(auc)-book.ref_auc)),
            'folds_mejora':int((np.array(auc)>book.ref_auc).sum())})
    return pd.DataFrame(rows),pd.DataFrame(summary),pred


def analyze(book):
    out=book.out;points=contexts(book);stab=stability(book,points)
    maximum=book.best(points);stable,recommended,note=choose(book,points,stab)
    chosen={'maximo_numerico':maximum,'mejor_region_estable':stable,'recomendada':recommended}
    notes={'global':note}
    for arch in ARCHITECTURES:
        subset=[p for p in points if p['arch']==arch];st=stab.loc[stab.arch.eq(arch)]
        _,rec,comment=choose(book,subset,st);notes[arch]=comment
        chosen['maximo_'+arch]=book.best(subset);chosen['robusta_'+arch]=rec
    chosen['alternativa_compacta']=chosen['robusta_Compacta']
    records=[];fold_rows=[]
    for r in book.records.values():
        records.append({k:v for k,v in r.items() if k not in ['point','folds','weights']})
        records[-1].update({'efectivo_'+k:v for k,v in zip(KEYS,r['weights'])})
        fold_rows.extend({'id':r['id'],**f} for f in r['folds'])
    query_rows=[]
    for i,q in enumerate(book.queries):
        p=unpack(q['point']);query_rows.append({'consulta':i+1,'id':book.records[q['key']]['id'],
            **{k:q[k] for k in ['arch','stage','new_for_architecture','cache_hit']},
            **{'w_'+k:float(v) for k,v in zip(FAMILIES,p['outer'])},
            **{'a_'+str(i+1):float(v) for i,v in enumerate(p['cat'])},'b_N1':float(p['neural'])})
    lofo_folds,lofo_summary,lofo_pred=lofo(book)
    probabilities={};finalists=[];deltas=[]
    for role,p in chosen.items():
        r=book.records[key(p)];probabilities[r['id']]=book.probability(p)
        finalists.append({'papel':role,'id':r['id'],'arch':p['arch'],**{k:r[k] for k in
            ['auc_cv_media','auc_cv_std','auc_oof_agrupado','log_loss_oof','brier_oof','n_componentes','delta_auc_vs_multibooster','folds_mejora','peor_delta_fold']},
            **{'w_'+k:float(v) for k,v in zip(FAMILIES,p['outer'])},'a_CAT':[str(v) for v in p['cat']],'b_N1':str(p['neural'])})
    for ref in REFERENCES:probabilities[ref]=book.saved[ref].to_numpy()
    for role,p in chosen.items():
        a=book.records[key(p)];refs={PRIMARY:book.ref_auc}
        for label in ['alternativa_compacta','robusta_Minima']:
            pp=chosen[label];r=book.records[key(pp)];refs[label]=np.array([f['roc_auc'] for f in r['folds']])
        for ref,b in refs.items():
            for f,(aa,bb) in enumerate(zip([v['roc_auc'] for v in a['folds']],b),1):
                deltas.append({'papel':role,'id':a['id'],'referencia':ref,'fold':f,'delta_auc':aa-bb})
    masks=populations(book.data);masks.update({'Pico llamadas anteriores':book.data.pico.to_numpy(),'Fuera del pico':~book.data.pico.to_numpy()})
    segments=[];dec_rows=[];pair_rows=[]
    for name,p in probabilities.items():
        for group,mask in masks.items():
            def local(prob):return metricas_segmento(pd.DataFrame({'RECARGA':book.data.RECARGA.to_numpy()[mask],'probabilidad':prob[mask]}),group)
            r=local(p);ref=local(probabilities[PRIMARY])
            segments.append({'id':name,'segmento':group,**{k:r[k] for k in ['n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','estado']},
                'delta_auc_vs_multibooster':r['roc_auc']-ref['roc_auc']})
        frame=book.data[['RECARGA','ANTIG']].copy();frame['probabilidad']=p
        frame['antig_grupo']=np.select([frame.ANTIG.le(3),frame.ANTIG.le(12)],['Nuevos','Medios'],default='Antiguos')
        pair,dec=descomponer_auc(frame,'antig_grupo','Antigüedad');pair['id']=name;dec['id']=name;pair_rows.append(pair);dec_rows.append(dec)
    metrics=pd.DataFrame(records).sort_values('auc_cv_media',ascending=False)
    queries=pd.DataFrame(query_rows);budgets=[]
    for arch in ARCHITECTURES:
        for stage in ['A','B','C','D']:
            q=queries.loc[queries.arch.eq(arch)&queries.stage.str.startswith(stage)]
            count=int(q.new_for_architecture.sum())
            if stage=='A':assert len(q)==287
            if stage=='B':assert count<=150
            if stage=='D':assert count<=50
            budgets.append({'arch':arch,'stage':stage,'consultas':len(q),'nuevas_para_arquitectura':count})
    tables={'comparacion_general':metrics,'metricas_contextos':queries,'metricas_por_fold':pd.DataFrame(fold_rows),
        'metricas_estabilidad':stab,'metricas_finalistas':pd.DataFrame(finalists),'metricas_deltas_finalistas':pd.DataFrame(deltas),
        'metricas_lofo_por_fold':lofo_folds,'metricas_lofo_resumen':lofo_summary,'metricas_presupuesto':pd.DataFrame(budgets),
        'metricas_por_segmento':pd.DataFrame(segments),'metricas_descomposicion_auc':pd.concat(dec_rows,ignore_index=True),
        'metricas_pares_auc':pd.concat(pair_rows,ignore_index=True)}
    for name,table in tables.items():table.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    pred=pd.concat([book.data,pd.DataFrame(probabilities,index=book.data.index)],axis=1)
    pred.to_csv(out/'predicciones_finalistas.csv',index=False,float_format='%.17g');lofo_pred.to_csv(out/'predicciones_lofo.csv',index=False,float_format='%.17g')
    selection={'roles':{k:pack(p) for k,p in chosen.items()},'ids':{k:book.records[key(p)]['id'] for k,p in chosen.items()},'notes':notes}
    save_json(out/'seleccion.json',selection)
    selected=chosen['recomendada'];effective_weights=effective(selected);components=[]
    for alias,w in zip(KEYS,effective_weights):
        meta=book.metadata[alias].copy();meta.update(alias=alias,peso_efectivo=float(w),peso_exacto=str(w),activo=w>0)
        if meta['modelo']=='MLP_S':
            meta['propuesta_reajuste_posterior']={'epocas_fijas':int(np.median([f['selected_epochs'] for f in meta['fold_artifacts']])),
                'regla':'mediana de cinco épocas internas históricas; no se seleccionan épocas usando test',
                'semilla':int(meta['fold_artifacts'][0]['refit_seed']),'regla_semilla':'semilla histórica de reajuste del fold 1'}
        components.append(meta)
    save_json(out/'configuracion_final_recomendada.json',{'id':book.records[key(selected)]['id'],
        'architecture':selected['arch'],'hierarchy':pack(selected),'component_order':KEYS,'components':components,
        'prediction_formula':'sum(peso_efectivo * probabilidad_componente); float64; sin intercepto o transformación',
        'training_performed_here':False,'local_evaluation_authorized':False,'final_refit_authorized':False,
        'refit_policy_status':'propuesta determinista documentada; ejecución posterior requiere autorización',
        'selection_is_independent_validation':False,'provenance_sources':book.sources})
    save_json(out/'registro_configuraciones.json',{'records':book.records,'queries':book.queries})
    plots(out,tables,chosen,book)
    for name,h in book.sources.items():assert digest(ROOT/name)==h,name
    m=load_json(out/'manifiesto.json');m.update({'status':'complete','unique_effective_configurations':len(book.records),
        'completed_stages':list(book.state['steps']),'recommended_id':selection['ids']['recomendada'],
        'maximum_id':selection['ids']['maximo_numerico'],'independent_generalization_evaluation':False,
        'lofo_uses_refined_regions':False,'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file() and p.name!='manifiesto.json'}})
    save_json(out/'manifiesto.json',m);result=verify(out)
    m['verification']=result;save_json(out/'manifiesto.json',m)


def plots(out,tables,chosen,book):
    folder=out/'graficos';folder.mkdir(exist_ok=True)
    def finish(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=140,bbox_inches='tight');plt.close(fig)
    q=tables['metricas_contextos'].merge(tables['comparacion_general'][['id','auc_cv_media']],on='id');q=q.drop_duplicates(['arch','id'])
    fig,ax=plt.subplots(figsize=(11,5))
    for arch,g in q.groupby('arch'):ax.hist(g.auc_cv_media,bins=35,alpha=.45,label=arch)
    ax.legend();ax.set(xlabel='AUC CV',ylabel='Configuraciones efectivas por arquitectura');finish(fig,'01_distribucion_auc.png')
    fig,ax=plt.subplots(figsize=(11,5))
    for arch,g in q.groupby('arch'):ax.scatter(g.w_MLP,g.auc_cv_media,s=8,alpha=.4,label=arch)
    ax.legend();ax.set(xlabel='Peso neuronal externo',ylabel='AUC CV');finish(fig,'02_peso_neuronal.png')
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for arch,ax in zip(ARCHITECTURES,axes):
        g=q.loc[q.arch.eq(arch)];im=ax.scatter(g.w_CAT,g.w_XGB,c=g.w_LGB,s=10,cmap='viridis');ax.set(title=arch,xlabel='Peso CAT',ylabel='Peso XGB')
    fig.colorbar(im,ax=axes.tolist(),label='Peso LGB');fig.savefig(folder/'03_boosters.png',dpi=140,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5));labels=['maximo_numerico','mejor_region_estable','recomendada','alternativa_compacta']
    for i,label in enumerate(labels):
        p=chosen[label];r=book.records[key(p)];neighbors=[book.records[key(v)]['auc_cv_media'] for v in transfer(p,[F(1,100)]) if key(v) in book.records]
        ax.scatter(np.full(len(neighbors),i),neighbors,s=15,alpha=.5);ax.scatter([i],[r['auc_cv_media']],marker='*',s=150,color='black')
    ax.set_xticks(range(4),labels,rotation=15);ax.set_ylabel('AUC CV; puntos = vecinos medidos; estrella = centro');finish(fig,'04_sensibilidad_local.png')
    fig,ax=plt.subplots(figsize=(12,5))
    for label in labels:
        r=book.records[key(chosen[label])];ax.plot(range(1,6),[f['roc_auc'] for f in r['folds']],marker='o',label=label)
    ax.plot(range(1,6),book.ref_auc,ls='--',label='Multibooster histórico');ax.legend(fontsize=8);ax.set(xlabel='Fold',ylabel='AUC');finish(fig,'05_finalistas_folds.png')
    fig,axes=plt.subplots(1,3,figsize=(15,5))
    for ax,metric in zip(axes,['auc_cv_media','log_loss_oof','brier_oof']):
        ax.scatter(range(4),[book.records[key(chosen[k])][metric] for k in labels]);ax.set_xticks(range(4),labels,rotation=60,ha='right',fontsize=7);ax.set_title(metric)
    finish(fig,'06_maximo_y_robusta.png')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for arch,ax in zip([*ARCHITECTURES,'Conjunta'],axes.flat):
        g=tables['metricas_lofo_por_fold'].loc[lambda d:d.seleccion.eq(arch)].sort_values('fold_omitido')
        for family in FAMILIES:ax.plot(g.fold_omitido,g['w_'+family],marker='o',label=family)
        ax.set(title=arch,xlabel='Fold omitido',ylabel='Peso elegido en cuatro folds',ylim=(-.02,1.02))
    axes.flat[0].legend(fontsize=8);finish(fig,'07_lofo_pesos.png')


def verify(out):
    out=Path(out);m=load_json(out/'manifiesto.json');assert m['status']=='complete'
    for name,h in {**m['sources'],**m['code_hashes']}.items():assert digest(ROOT/name)==h,name
    for name,h in m['artifact_hashes'].items():assert digest(out/name)==h,name
    assert notebook_hash()==m['notebook_source_sha256']
    inputs=load_inputs();assert inputs[-1]==m['sources'];data,matrix,saved,historical,*_=inputs
    registry=load_json(out/'registro_configuraciones.json');records=registry['records'];selected=load_json(out/'seleccion.json')
    for k,r in records.items():
        p=unpack(r['point']);assert key(p)==k;np.testing.assert_allclose([float(v) for v in effective(p)],r['weights'],atol=1e-15,rtol=0)
    q=pd.read_csv(out/'metricas_contextos.csv');budgets=pd.read_csv(out/'metricas_presupuesto.csv')
    assert (budgets.loc[budgets.stage.eq('A'),'consultas']==287).all()
    assert (budgets.loc[budgets.stage.eq('B'),'nuevas_para_arquitectura']<=150).all()
    assert (budgets.loc[budgets.stage.eq('D'),'nuevas_para_arquitectura']<=50).all()
    for query in registry['queries']:
        p=unpack(query['point']);assert key(p)==query['key'] and key(p) in records
    pred=pd.read_csv(out/'predicciones_finalistas.csv',float_precision='round_trip')
    for col in [*data.columns]:np.testing.assert_array_equal(pred[col],data[col])
    y=data.RECARGA.to_numpy()
    for role,pp in selected['roles'].items():
        p=unpack(pp);r=records[key(p)];prob=pred[r['id']].to_numpy();w=np.array([float(v) for v in effective(p)])
        assert (w>=0).all() and abs(w.sum()-1)<1e-14
        np.testing.assert_allclose(matrix@w,prob,atol=1e-15,rtol=0)
        assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
        aucs=np.array([roc_auc_score(y[data.fold.eq(f)],prob[data.fold.eq(f)]) for f in range(1,6)])
        checks={'auc_cv_media':aucs.mean(),'auc_cv_std':aucs.std(ddof=1),'auc_oof_agrupado':roc_auc_score(y,prob),
            'log_loss_oof':log_loss(y,prob),'brier_oof':brier_score_loss(y,prob)}
        for metric,value in checks.items():assert np.isclose(r[metric],value,atol=1e-12,rtol=0),(role,metric)
    final=load_json(out/'configuracion_final_recomendada.json');p=unpack(selected['roles']['recomendada'])
    assert [c['alias'] for c in final['components']]==KEYS
    np.testing.assert_allclose([c['peso_efectivo'] for c in final['components']],[float(v) for v in effective(p)],atol=1e-15,rtol=0)
    for component,w in zip(final['components'],effective(p)):
        assert component['peso_exacto']==str(w) and component['activo']==(w>0)
        for k,v in inputs[6][component['alias']].items():assert component[k]==v,(component['alias'],k)
    # Rehacer la elección en cuatro folds; empates nunca usan pérdidas del omitido.
    lo=pd.read_csv(out/'metricas_lofo_por_fold.csv');apoints={a:[unpack(v) for v in load_json(out/'estado_busqueda.json')['steps']['A_'+a]] for a in ARCHITECTURES}
    lo_pred=pd.read_csv(out/'predicciones_lofo.csv',float_precision='round_trip')
    for col in data.columns:np.testing.assert_array_equal(lo_pred[col],data[col])
    for row in lo.itertuples():
        candidates=apoints[row.seleccion] if row.seleccion!='Conjunta' else [p for ps in apoints.values() for p in ps]
        def order(p):
            r=records[key(p)];return (-np.mean([v['roc_auc'] for v in r['folds'] if v['fold']!=row.fold_omitido]),r['n_componentes'],key(p),p['arch'])
        best=min(candidates,key=order);assert records[key(best)]['id']==row.id and best['arch']==row.arch_elegida
        ix=data.fold.eq(row.fold_omitido).to_numpy();k=key(best)
        original=historical[k]['p'] if k in historical else matrix@np.array([float(v) for v in effective(best)])
        np.testing.assert_allclose(lo_pred['LOFO_'+row.seleccion].to_numpy()[ix],original[ix],atol=1e-15,rtol=0)
        assert np.isclose(roc_auc_score(y[ix],original[ix]),row.auc_fold_omitido,atol=1e-12,rtol=0)
        assert np.isclose(-order(best)[0],row.media_cuatro_folds,atol=1e-12,rtol=0)
    for row in pd.read_csv(out/'metricas_lofo_resumen.csv').itertuples():
        p=lo_pred['LOFO_'+row.seleccion].to_numpy();metrics,_=score(data,p)
        for k,v in metrics.items():assert np.isclose(getattr(row,k),v,atol=1e-12,rtol=0)
    return {'status':'PASS','effective_configurations':len(records),'finalist_roles':len(selected['roles']),
        'LOFO_selections':len(lo),'new_training':0,'models_loaded':0,'inference':0}
