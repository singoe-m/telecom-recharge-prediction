"""Análisis de capacidad: reutiliza S, no selecciona semillas ni consulta holdout."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from capacidad import (ROOT,PHASE,R14,R15,S_ID,ARQUITECTURAS,SEMILLAS,PARAMETROS_ESPERADOS,
    leer,load,save,read_csv,digest,hash_indices,hash_obj,rel,ahora,snapshot4,
    metricas,fidelidad,mascaras)

def fuente(run,name,seed):return (R15/'modelos'/S_ID if name=='MLP_S' else Path(run)/'modelos'/name)/f's{seed}'

def evaluar(run):
    run=Path(run);data,fold,cfg,targets,sources=leer();y=data.RECARGA.to_numpy()
    refs=read_csv(R14/'referencias_oof.csv');np.testing.assert_array_equal(refs.ID,data.ID);np.testing.assert_array_equal(refs.fold,fold)
    q=refs.W00300.to_numpy();teacher_cv=float(np.mean([metricas(y[fold==f],q[fold==f])['roc_auc'] for f in range(1,6)]))
    c14=read_csv(R14/'metricas_por_semilla.csv').query("configuracion=='KD_00_SUPERVISED'").set_index('semilla')
    ff=[];ss=[];pp=[];hh=[];costs=[]
    for name in ARQUITECTURAS:
        for seed in SEMILLAS:
            chunks=[];fm=[]
            for f in range(1,6):
                folder=fuente(run,name,seed)/f'F{f}';r=load(folder/'resultado.json')
                assert r['epocas']==56
                pred=read_csv(folder/'predicciones.csv');valid=np.flatnonzero(fold==f)
                assert digest(folder/'predicciones.csv')==r['artifact_hashes']['predicciones.csv']
                np.testing.assert_array_equal(pred.row_index,valid);np.testing.assert_array_equal(pred.ID,data.ID.iloc[valid])
                np.testing.assert_array_equal(pred.RECARGA,y[valid]);chunks.append(pred)
                m=metricas(y[valid],pred.p_student);fm.append(m)
                ff.append({'arquitectura':name,'semilla':seed,'fold':f,**m})
                h=read_csv(folder/'historial.csv')
                np.testing.assert_array_equal(h.epoca,np.arange(1,57))
                if name=='MLP_S':
                    h=h.rename(columns={'BCE_real_ajuste_eval':'BCE_real_T1','BCE_teacher_ajuste_eval':'BCE_teacher_T1'})
                h['arquitectura']=name;hh.append(h)
                size=(folder/'modelo.pt').stat().st_size
                pre=ROOT/r.get('preprocesador_path',r.get('preprocessor_path',''))
                costs.append({'arquitectura':name,'semilla':seed,'fold':f,'parametros':PARAMETROS_ESPERADOS[name],
                    'modelo_bytes':size,'preprocesador_bytes':pre.stat().st_size if pre.is_file() else 1889,
                    'ajuste_s':r.get('ajuste_con_diagnosticos_s',r.get('entrenamiento_con_diagnosticos_s'))})
            oof=pd.concat(chunks,ignore_index=True).sort_values('row_index').reset_index(drop=True)
            np.testing.assert_array_equal(oof.ID,data.ID);np.testing.assert_array_equal(oof.fold,fold)
            if name!='MLP_S':
                (run/'predicciones_oof').mkdir(exist_ok=True)
                oof.to_csv(run/'predicciones_oof'/f'{name}_s{seed}.csv',index=False,float_format='%.17g')
            p=oof.p_student.to_numpy();aucs=np.array([m['roc_auc'] for m in fm])
            auc=float(aucs.mean());control=float(c14.loc[seed,'auc_cv_media'])
            ss.append({'arquitectura':name,'semilla':seed,'auc_cv_media':auc,'auc_cv_std':float(aucs.std(ddof=1)),
                'auc_cv_min':float(aucs.min()),'auc_cv_max':float(aucs.max()),**{'oof_'+k:v for k,v in metricas(y,p).items()},
                **fidelidad(p,q),'delta_control':auc-control,'brecha_teacher':teacher_cv-auc,
                'fraccion_recuperada':(auc-control)/(teacher_cv-control),'objetivo':auc>=teacher_cv-.0005})
            for pop,mask in mascaras(data).items():
                ym=y[mask];pp.append({'arquitectura':name,'semilla':seed,'poblacion':pop,'n':len(ym),
                    'positivos':int(ym.sum()),'negativos':int(len(ym)-ym.sum()),'prevalencia':float(ym.mean()),
                    **metricas(ym,p[mask]),**fidelidad(p[mask],q[mask])})
    folds=pd.DataFrame(ff);seeds=pd.DataFrame(ss);pops=pd.DataFrame(pp);hist=pd.concat(hh,ignore_index=True);cost=pd.DataFrame(costs)
    baseline=seeds.query("arquitectura=='MLP_S'").set_index('semilla')
    seeds['delta_MLP_S']=seeds.auc_cv_media-seeds.semilla.map(baseline.auc_cv_media)
    pairs=[]
    for r in folds.itertuples():
        b=folds.loc[folds.arquitectura.eq('MLP_S')&folds.semilla.eq(r.semilla)&folds.fold.eq(r.fold)].iloc[0]
        pairs.append({'arquitectura':r.arquitectura,'semilla':r.semilla,'fold':r.fold,
            'delta_auc_S':r.roc_auc-b.roc_auc,'delta_log_loss_S':r.log_loss-b.log_loss,'delta_brier_S':r.brier_score-b.brier_score})
    pairs=pd.DataFrame(pairs)
    summary=seeds.groupby('arquitectura',sort=False).agg(auc_cv_media=('auc_cv_media','mean'),DE_semillas=('auc_cv_media','std'),
        auc_min_semilla=('auc_cv_media','min'),auc_max_semilla=('auc_cv_media','max'),
        auc_oof_media=('oof_roc_auc','mean'),log_loss_oof_media=('oof_log_loss','mean'),brier_oof_media=('oof_brier_score','mean'),
        AP_oof_media=('oof_average_precision','mean'),mse_teacher=('mse','mean'),mae_teacher=('mae','mean'),
        pearson_teacher=('pearson','mean'),spearman_teacher=('spearman','mean'),KL_teacher=('kl_teacher_student','mean'),
        delta_control=('delta_control','mean'),delta_MLP_S=('delta_MLP_S','mean'),brecha_teacher=('brecha_teacher','mean'),
        fraccion_recuperada=('fraccion_recuperada','mean'),semillas_objetivo=('objetivo','sum')).reset_index()
    summary=summary.merge(cost.groupby('arquitectura')[['modelo_bytes','preprocesador_bytes','parametros']].mean().reset_index(),on='arquitectura')
    summary['payload_bytes']=summary.modelo_bytes+summary.preprocesador_bytes
    summary['compresion_payload']=9402434/summary.payload_bytes
    for name,table in [('metricas_por_fold.csv',folds),('metricas_por_semilla.csv',seeds),('metricas_resumen.csv',summary),
        ('metricas_deltas_pareados.csv',pairs),('metricas_poblaciones.csv',pops),('metricas_historiales.csv',hist),('metricas_costos_comparacion.csv',cost)]:
        table.to_csv(run/name,index=False,float_format='%.17g')
    graficar(run,summary,seeds,pairs,hist)
    save(run/'evaluacion.json',{'status':'complete','modelos_nuevos':30,'modelos_referencias_reentrenados':0,
        'parametros_esperados':PARAMETROS_ESPERADOS,'OOF_individuales':9,'inferencia_T':1,'epocas':56,
        'objetivo':teacher_cv-.0005,'referencia_teacher':teacher_cv})
    return summary

def graficar(run,summary,seeds,pairs,hist):
    folder=run/'graficos';folder.mkdir(exist_ok=True)
    def finish(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=120,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].errorbar(summary.parametros,summary.auc_cv_media,yerr=summary.DE_semillas,fmt='o-',capsize=3)
    axes[1].errorbar(summary.payload_bytes/1024,summary.auc_cv_media,yerr=summary.DE_semillas,fmt='o-',capsize=3)
    for ax,xlabel in zip(axes,['Parámetros neuronales','Payload modelo+preprocesador (KiB)']):
        ax.set(xlabel=xlabel,ylabel='AUC CV medio entre semillas');ax.axhline(.919850647439,ls=':',label='Objetivo');ax.axhline(.920350647439,ls='--',label='Teacher');ax.legend()
    finish(fig,'01_capacidad_tamano_auc.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,g in hist.groupby('arquitectura'):
        avg=g.groupby('epoca').mean(numeric_only=True)
        axes[0].plot(avg.index,avg.BCE_real_T1,label=name);axes[1].plot(avg.index,avg.BCE_teacher_T1,label=name)
    for ax,title in zip(axes,['BCE real de entrenamiento, eval T=1','BCE teacher de entrenamiento, eval T=1']):ax.set(title=title,xlabel='Época',ylabel='BCE');ax.legend()
    finish(fig,'02_convergencia.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,name in zip(axes,['MLP_M','MLP_L']):
        p=pairs.loc[pairs.arquitectura.eq(name)].pivot(index='semilla',columns='fold',values='delta_auc_S');lim=max(abs(p.to_numpy()).max(),1e-8)
        im=ax.imshow(p,aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
        for i in range(3):
            for j in range(5):ax.text(j,i,f'{p.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8)
        ax.set(title=name+' − MLP_S',xticks=range(5),xticklabels=p.columns,yticks=range(3),yticklabels=p.index,xlabel='Fold',ylabel='Semilla');fig.colorbar(im,ax=ax)
    finish(fig,'03_deltas_pareados.png')

def seleccionar(run):
    run=Path(run);s=read_csv(run/'metricas_resumen.csv').set_index('arquitectura')
    f=read_csv(run/'metricas_por_fold.csv');plan=load(run/'plan.json')
    ranking=s.sort_values('auc_cv_media',ascending=False,kind='stable');maximum=ranking.index[0];chosen=maximum;reasons=[]
    for smaller in sorted(ARQUITECTURAS,key=lambda n:PARAMETROS_ESPERADOS[n]):
        if PARAMETROS_ESPERADOS[smaller]>=PARAMETROS_ESPERADOS[chosen]:continue
        delta=float(s.loc[chosen,'auc_cv_media']-s.loc[smaller,'auc_cv_media'])
        a=f.loc[f.arquitectura.eq(chosen)].set_index(['semilla','fold']).roc_auc
        b=f.loc[f.arquitectura.eq(smaller)].set_index(['semilla','fold']).roc_auc
        wins=int(((a-b)>0).sum())
        if delta<=plan['tiny_auc_delta'] and wins<12:
            reasons.append(f'{chosen} mejora {delta:.9f} y gana {wins}/15: favorecer {smaller} por tamaño.');chosen=smaller
    if not reasons:reasons=['Se conserva el máximo numérico de AUC CV; no se activa la excepción predefinida por ganancia diminuta/inconsistente.']
    selection={'status':'frozen','created_utc':ahora(),'maximo_numerico':maximum,'seleccionada':chosen,'razones':reasons,
        'architecture':{'hidden':ARQUITECTURAS[chosen],'dropout':.2},'features':load(R14/'plan_congelado.json')['features'],
        'alpha':.75,'T_loss':4.,'inference_T':1.,'epochs':56,'seed_final':20001,'learning_rate':.001,'weight_decay':.0001,'batch_size':512,
        'auc_cv_media':float(s.loc[chosen,'auc_cv_media']),'DE_semillas':float(s.loc[chosen,'DE_semillas']),
        'objetivo_alcanzado':bool(s.loc[chosen,'auc_cv_media']>=.919850647439),'scope':'Solo desarrollo; ningún holdout o test de Kaggle para selección.',
        'metrics_sha256':digest(run/'metricas_resumen.csv'),'predictive_seed_selection':False,
        'benchmarks_secundarios':'No modifican α/T/épocas ni abren nuevas rondas.'}
    if (run/'seleccion_congelada.json').exists():
        previous=load(run/'seleccion_congelada.json');assert previous['seleccionada']==chosen;return previous
    save(run/'seleccion_congelada.json',selection)
    assert snapshot4()==load(run/'SUB004_protegido.json')
    return selection
