"""Evaluación descriptiva y auditoría independiente de nueve vectores OOF individuales."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss,average_precision_score
from contexto import (ROOT,PHASE,read_csv,load,save,digest,hash_indices,rel,snapshot_sub,ahora,
    verificar_recibo,check_probability)
from students import CONFIGURACIONES,SEMILLAS,auditar_parejas,verificar_plan_students
from fuentes_students import BENCH
sys.path.insert(0,str(ROOT/'08_Benchmark_MLP/soporte'))
from analisis_mlp import masks as poblaciones_historicas

KL_EPS=1e-15

def metricas(y,p):
    y=np.asarray(y);p=check_probability(p);both=len(np.unique(y))==2
    auc=float(roc_auc_score(y,p)) if both else np.nan
    return {'roc_auc':auc,'gini':2*auc-1,'log_loss':float(log_loss(y,p,labels=[0,1])),
        'brier_score':float(brier_score_loss(y,p)),
        'average_precision':float(average_precision_score(y,p)) if y.sum() else np.nan}

def fidelidad(p,q):
    p=check_probability(p);q=check_probability(q)
    pc=np.clip(p,KL_EPS,1-KL_EPS);qc=np.clip(q,KL_EPS,1-KL_EPS)
    # Clipping solo en argumentos de log; MSE, MAE y correlaciones usan probabilidades originales.
    kl=np.mean(q*(np.log(qc)-np.log(pc))+(1-q)*(np.log1p(-qc)-np.log1p(-pc)))
    varying=len(p)>1 and np.std(p)>0 and np.std(q)>0
    return {'mse':float(np.mean((p-q)**2)),'mae':float(np.mean(np.abs(p-q))),
        'pearson':float(np.corrcoef(p,q)[0,1]) if varying else np.nan,
        'spearman':float(spearmanr(p,q).statistic) if varying else np.nan,
        'kl_teacher_student':float(kl),'epsilon_logs':KL_EPS,
        'n_student_extremos_log':int(((p<KL_EPS)|(p>1-KL_EPS)).sum()),
        'n_teacher_extremos_log':int(((q<KL_EPS)|(q>1-KL_EPS)).sum())}

def comprobar_metricas(y,p,calculadas):
    """Otra formulación: rangos, pérdida manual y AP por grupos de empates."""
    y=np.asarray(y);p=np.asarray(p,dtype=np.float64);n1=int(y.sum());n0=len(y)-n1
    ranks=rankdata(p,method='average')
    auc=(ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
    clipped=np.clip(p,np.finfo(np.float64).eps,1-np.finfo(np.float64).eps)
    ll=float(np.mean(-(y*np.log(clipped)+(1-y)*np.log1p(-clipped))))
    order=np.argsort(-p,kind='stable');ys=y[order];ps=p[order]
    ends=np.r_[np.flatnonzero(np.diff(ps)!=0),len(ps)-1]
    tp=np.cumsum(ys)[ends];precision=tp/(ends+1);recall=tp/n1
    ap=float(np.sum(np.diff(np.r_[0,recall])*precision))
    manual={'roc_auc':auc,'gini':2*auc-1,'log_loss':ll,'brier_score':float(np.mean((p-y)**2)),
            'average_precision':ap}
    for key,value in manual.items():np.testing.assert_allclose(value,calculadas[key],atol=1e-12,rtol=0)

def mascaras(data):
    result=poblaciones_historicas(data)
    peak=np.isclose(data.SEGUNDOS_TRAFICO_ANTERIOR,28938.672875,atol=1e-6,rtol=0)
    result.update({'Pico llamadas anteriores':peak,'Fuera del pico':~peak})
    return result

def evaluar_students(run):
    run=Path(run);plan,data,assignment,targets=verificar_plan_students(run)
    assert load(run/'manifiesto.json')['status'] in ['entrenamiento_completo','complete']
    refs=read_csv(run/'referencias_oof.csv');y=data.RECARGA.to_numpy();q=refs.W00300.to_numpy()
    for col in ['ID','RECARGA']:np.testing.assert_array_equal(refs[col],data[col])
    np.testing.assert_array_equal(refs.fold,assignment)
    registry=load(run/'registro_students.json');assert len(registry)==45
    for key,v in registry.items():
        path=run/'modelos'/key
        assert v['status']=='complete' and digest(path/'resultado.json')==v['resultado_sha256']
        receipt=verificar_recibo(path,v['context_token'])
        assert receipt['epocas']==56 and receipt['parametros_entrenables']==3969
        assert receipt['checkpoint_oficial']=='ultima_epoca_56' and receipt['max_delta_recarga']<=1e-7
        outer=receipt['fold'];fit=np.flatnonzero(assignment!=outer)
        assert receipt['fit_indices_sha256']==hash_indices(fit) and receipt['fit_ids_sha256']==hash_indices(data.ID.iloc[fit])
        assert digest(ROOT/receipt['preprocessor_path'])==receipt['preprocessor_sha256']
    pairs=auditar_parejas(run);fold_rows=[];summary=[];fidelity=[];pop_rows=[];histories=[];probs={}
    masks=mascaras(data);ref_metrics=[];ref_pop=[]
    for name in ['W00300','N1_historico']:
        rp=refs[name].to_numpy();fm=[]
        for f in range(1,6):fm.append(metricas(y[assignment==f],rp[assignment==f]))
        ref_metrics.append({'modelo':name,'auc_cv_media':float(np.mean([r['roc_auc'] for r in fm])),
            'auc_cv_std':float(np.std([r['roc_auc'] for r in fm],ddof=1)),**{'oof_'+k:v for k,v in metricas(y,rp).items()}})
        for pop,mask in masks.items():ref_pop.append({'modelo':name,'poblacion':pop,**metricas(y[mask],rp[mask])})
    ref_metrics=pd.DataFrame(ref_metrics);ref_cv=float(ref_metrics.set_index('modelo').loc['W00300','auc_cv_media'])
    np.testing.assert_allclose(ref_cv,.920350647439,atol=1e-12,rtol=0)
    teacher_fold={f:metricas(y[assignment==f],q[assignment==f]) for f in range(1,6)}
    for name,alpha in CONFIGURACIONES.items():
        for seed in SEMILLAS:
            path=run/'predicciones_oof'/f'{name}_s{seed}.csv';oof=read_csv(path)
            np.testing.assert_array_equal(oof.row_index,np.arange(len(data)));np.testing.assert_array_equal(oof.ID,data.ID)
            np.testing.assert_array_equal(oof.RECARGA,y);np.testing.assert_array_equal(oof.fold,assignment)
            p=check_probability(oof.p_student);probs[(name,seed)]=p
            fm=[]
            for f in range(1,6):
                mask=assignment==f;direct=read_csv(run/'modelos'/name/f's{seed}'/f'F{f}'/'predicciones.csv')
                np.testing.assert_array_equal(direct.row_index,np.flatnonzero(mask))
                np.testing.assert_array_equal(direct.ID,data.ID[mask]);np.testing.assert_array_equal(direct.p_student,p[mask])
                m=metricas(y[mask],p[mask]);comprobar_metricas(y[mask],p[mask],m);fm.append(m)
                fold_rows.append({'configuracion':name,'alpha':alpha,'semilla':seed,'fold':f,**m})
                fidelity.append({'configuracion':name,'alpha':alpha,'semilla':seed,'alcance':'fold','fold':f,**fidelidad(p[mask],q[mask])})
                h=read_csv(run/'modelos'/name/f's{seed}'/f'F{f}'/'historial.csv')
                np.testing.assert_array_equal(h.epoca,np.arange(1,57));assert np.isfinite(h.select_dtypes('number')).all().all()
                histories.append(h)
            whole=metricas(y,p);comprobar_metricas(y,p,whole)
            aucs=np.array([m['roc_auc'] for m in fm])
            summary.append({'configuracion':name,'alpha':alpha,'semilla':seed,'auc_cv_media':float(aucs.mean()),
                'auc_cv_std':float(aucs.std(ddof=1)),'auc_cv_min':float(aucs.min()),'auc_cv_max':float(aucs.max()),
                **{'oof_'+k:v for k,v in whole.items()},
                **{'media_fold_'+k:float(np.mean([v[k] for v in fm])) for k in ['log_loss','brier_score','average_precision']},
                'delta_auc_cv_teacher':float(aucs.mean()-ref_cv),
                'folds_mejora_teacher':int(sum(fm[f-1]['roc_auc']>teacher_fold[f]['roc_auc'] for f in range(1,6)))})
            fidelity.append({'configuracion':name,'alpha':alpha,'semilla':seed,'alcance':'OOF','fold':None,**fidelidad(p,q)})
            for pop,mask in masks.items():
                ym=y[mask];pop_rows.append({'configuracion':name,'alpha':alpha,'semilla':seed,'poblacion':pop,
                    'n':len(ym),'positivos':int(ym.sum()),'negativos':int(len(ym)-ym.sum()),'prevalencia':float(ym.mean()),
                    'auc_no_definida_motivo':None if len(np.unique(ym))==2 else 'Solo una clase en el segmento',
                    **metricas(ym,p[mask]),**fidelidad(p[mask],q[mask])})
    folds=pd.DataFrame(fold_rows);summary=pd.DataFrame(summary);fidelity=pd.DataFrame(fidelity);pop=pd.DataFrame(pop_rows)
    control=summary.loc[summary.configuracion.eq('KD_00_SUPERVISED')].set_index('semilla')
    for col in ['auc_cv_media','oof_roc_auc','oof_log_loss','oof_brier_score','oof_average_precision']:
        summary['delta_'+col+'_supervisado']=summary[col]-summary.semilla.map(control[col])
    paired=[]
    for r in folds.itertuples():
        base=folds.loc[folds.configuracion.eq('KD_00_SUPERVISED')&folds.semilla.eq(r.semilla)&folds.fold.eq(r.fold)].iloc[0]
        paired.append({'configuracion':r.configuracion,'alpha':r.alpha,'semilla':r.semilla,'fold':r.fold,
            **{'delta_'+k:getattr(r,k)-base[k] for k in ['roc_auc','gini','log_loss','brier_score','average_precision']},
            'delta_auc_teacher':r.roc_auc-teacher_fold[r.fold]['roc_auc']})
    paired=pd.DataFrame(paired)
    summary['folds_mejora_supervisado']=[int((paired.loc[paired.configuracion.eq(r.configuracion)&paired.semilla.eq(r.semilla),'delta_roc_auc']>0).sum()) for r in summary.itertuples()]
    aggregate=summary.groupby(['configuracion','alpha'],sort=False).agg(
        auc_cv_media_semillas=('auc_cv_media','mean'),auc_cv_std_entre_semillas=('auc_cv_media','std'),
        auc_cv_min_semilla=('auc_cv_media','min'),auc_cv_max_semilla=('auc_cv_media','max'),
        auc_oof_media_semillas=('oof_roc_auc','mean'),log_loss_oof_media=('oof_log_loss','mean'),
        brier_oof_media=('oof_brier_score','mean'),AP_oof_media=('oof_average_precision','mean'),
        delta_cv_control_media=('delta_auc_cv_media_supervisado','mean'),
        delta_cv_control_mediana=('delta_auc_cv_media_supervisado','median'),
        delta_cv_control_std_semillas=('delta_auc_cv_media_supervisado','std'),
        delta_cv_teacher_media=('delta_auc_cv_teacher','mean'),
        semillas_mejora_control=('delta_auc_cv_media_supervisado',lambda v:int((v>0).sum())),
        semillas_objetivo_compresion=('delta_auc_cv_teacher',lambda v:int((v>=-.0005).sum()))).reset_index()
    pop_control=pop.loc[pop.configuracion.eq('KD_00_SUPERVISED')].set_index(['semilla','poblacion'])
    pop['delta_auc_supervisado']=[r.roc_auc-pop_control.loc[(r.semilla,r.poblacion),'roc_auc'] for r in pop.itertuples()]
    pop_mean=pop.groupby(['configuracion','poblacion'],sort=False).agg(
        n=('n','first'),positivos=('positivos','first'),negativos=('negativos','first'),prevalencia=('prevalencia','first'),
        auc_media_semillas=('roc_auc','mean'),auc_std_semillas=('roc_auc','std'),
        delta_auc_control_media=('delta_auc_supervisado','mean'),log_loss_media=('log_loss','mean'),
        brier_media=('brier_score','mean'),mse_teacher_media=('mse','mean')).reset_index()
    outputs={'metricas_por_fold.csv':folds,'metricas_por_semilla.csv':summary,'metricas_resumen_semillas.csv':aggregate,
        'metricas_deltas_pareados.csv':paired,'metricas_fidelidad.csv':fidelity,'metricas_poblaciones.csv':pop,
        'metricas_poblaciones_resumen.csv':pop_mean,'metricas_referencias_historicas.csv':ref_metrics,
        'metricas_referencias_poblaciones.csv':pd.DataFrame(ref_pop),'metricas_historiales.csv':pd.concat(histories,ignore_index=True)}
    for name,table in outputs.items():table.to_csv(run/name,index=False,float_format='%.17g')
    draw(run,outputs)
    documentar(run,outputs)
    assert snapshot_sub()==load(run/'proteccion_SUB004.json')
    qa={'estado':'PASS','ajustes_students':45,'teachers_reentrenados':0,'OOF_individuales':9,
        'filas_por_OOF':len(data),'inicializaciones_y_RNG_pareados':len(pairs),'epocas_por_student':56,
        'metricas_por_formulacion_independiente':True,'recarga_validada_en_45_students':True,
        'promedio_de_predicciones_entre_semillas':False,'SUB004_intacto':True,
        'KL_direccion':'Bernoulli teacher OOF || Bernoulli student OOF','epsilon_solo_logs':KL_EPS}
    save(run/'auditoria_final.json',qa)
    m=load(run/'manifiesto.json');m.update(status='complete',finalizado_utc=ahora(),auditoria=qa,
        artifact_hashes={relpath.relative_to(run).as_posix():digest(relpath) for relpath in run.rglob('*')
                        if relpath.is_file() and relpath.name!='manifiesto.json'})
    save(run/'manifiesto.json',m)
    return outputs

def draw(run,tables):
    graph=run/'graficos';graph.mkdir(exist_ok=True)
    def finish(fig,name):fig.tight_layout();fig.savefig(graph/name,dpi=120,bbox_inches='tight');plt.close(fig)
    summary=tables['metricas_por_semilla.csv'];hist=tables['metricas_historiales.csv'];refs=tables['metricas_referencias_historicas.csv']
    fig,ax=plt.subplots(figsize=(8,4))
    for seed,g in summary.groupby('semilla'):ax.plot(g.alpha,g.auc_cv_media,'o-',label=f'Semilla {seed}')
    for r in refs.itertuples():ax.axhline(r.auc_cv_media,ls='--',label=r.modelo+' histórico')
    ax.set(xlabel='α',ylabel='AUC CV medio',xticks=[0,.5,1]);ax.legend(fontsize=8);finish(fig,'01_auc_alpha.png')
    fig,axes=plt.subplots(1,3,figsize=(16,4))
    for name,g in hist.groupby('configuracion',sort=False):
        av=g.groupby('epoca').mean(numeric_only=True)
        for ax,col,title in zip(axes,['loss_efectiva_online_dropout','BCE_real_ajuste_eval','BCE_teacher_ajuste_eval'],
            ['Objetivo efectivo online: targets distintos','BCE real · entrenamiento, eval','BCE teacher · entrenamiento, eval']):
            ax.plot(av.index,av[col],label=name);ax.set(title=title,xlabel='Época',ylabel='BCE')
    axes[-1].legend(fontsize=7);finish(fig,'02_convergencia.png')
    pairs=tables['metricas_deltas_pareados.csv'];fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,name in zip(axes,['KD_01_HYBRID','KD_02_PURE']):
        p=pairs.loc[pairs.configuracion.eq(name)].pivot(index='semilla',columns='fold',values='delta_roc_auc')
        vmax=max(abs(p.to_numpy()).max(),1e-8);im=ax.imshow(p,cmap='RdBu',vmin=-vmax,vmax=vmax,aspect='auto')
        for i in range(3):
            for j in range(5):ax.text(j,i,f'{p.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8)
        ax.set(title=name,xlabel='Fold externo',ylabel='Semilla',xticks=range(5),xticklabels=p.columns,yticks=range(3),yticklabels=p.index)
        fig.colorbar(im,ax=ax,label='Δ AUC frente al control pareado')
    finish(fig,'03_deltas_pareados.png')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,col,title in zip(axes,['oof_log_loss','oof_brier_score'],['Log Loss OOF','Brier OOF']):
        g=summary.groupby('alpha')[col].agg(['mean','std']);ax.errorbar(g.index,g['mean'],yerr=g['std'],fmt='o-',capsize=4)
        ax.set(title=title+' · media ± DE entre 3 semillas',xlabel='α',xticks=[0,.5,1])
    finish(fig,'04_metricas_probabilisticas.png')
    fid=tables['metricas_fidelidad.csv'].query("alcance=='OOF'")
    merged=summary.merge(fid[['configuracion','semilla','mse','spearman']],on=['configuracion','semilla'])
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for name,g in merged.groupby('configuracion',sort=False):
        axes[0].scatter(g.mse,g.auc_cv_media,label=name);axes[1].scatter(g.spearman,g.auc_cv_media,label=name)
    axes[0].set(xlabel='MSE vs teacher OOF',ylabel='AUC CV',title='Probabilidades y calidad predictiva')
    axes[1].set(xlabel='Spearman vs teacher OOF',ylabel='AUC CV',title='Ordenación y calidad predictiva');axes[1].legend(fontsize=7)
    finish(fig,'05_fidelidad.png')
    pops=tables['metricas_poblaciones_resumen.csv'];p=pops.pivot(index='poblacion',columns='configuracion',values='delta_auc_control_media')
    p=p[['KD_01_HYBRID','KD_02_PURE']];fig,ax=plt.subplots(figsize=(8,9));vmax=max(np.nanmax(abs(p.to_numpy())),1e-8)
    im=ax.imshow(p,cmap='RdBu',vmin=-vmax,vmax=vmax,aspect='auto')
    for i in range(len(p)):
        for j in range(2):ax.text(j,i,f'{p.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8)
    ax.set(xticks=[0,1],xticklabels=['α=0.5','α=1'],yticks=range(len(p)),yticklabels=p.index,
        title='Δ AUC por población · media de deltas pareados por semilla')
    fig.colorbar(im,ax=ax);finish(fig,'06_poblaciones.png')

def documentar(run,tables):
    a=tables['metricas_resumen_semillas.csv'];s=tables['metricas_por_semilla.csv'];pairs=tables['metricas_deltas_pareados.csv']
    fid=tables['metricas_fidelidad.csv'].query("alcance=='OOF'");cost=read_csv(run/'metricas_costos_students.csv')
    teacher=load(ROOT/load(run/'plan_congelado.json')['teacher_run']/'manifiesto.json')
    teacher_run=ROOT/load(run/'plan_congelado.json')['teacher_run']
    base=(teacher_run/'conclusiones_soft_targets.md').read_text(encoding='utf-8').split('## Prueba de concepto del student pendiente')[0]
    lines=[base.rstrip(),'','## Observaciones: prueba de concepto del student','',
        f'Ejecución: `{rel(run)}`. Se completaron 45 ajustes de MLP N1, 56 épocas cada uno, α=0/0.5/1 y tres semillas, sin nuevos teachers ni selección de checkpoints. Se conservaron nueve vectores OOF de modelos individuales; no se promediaron predicciones entre semillas.','',
        '| Configuración | AUC CV media semillas | DE semillas | Δ control | Δ teacher | Semillas favorables/control | Semillas con pérdida ≤0.0005 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in a.itertuples():lines.append(f'| {r.configuracion} | {r.auc_cv_media_semillas:.9f} | {r.auc_cv_std_entre_semillas:.9f} | {r.delta_cv_control_media:+.9f} | {r.delta_cv_teacher_media:+.9f} | {r.semillas_mejora_control}/3 | {r.semillas_objetivo_compresion}/3 |')
    lines+=['','El control principal es KD_00, pareado por fold y semilla. N1 histórico y W00300 son referencias históricas con selección previa y políticas de épocas diferentes. Los teachers internos generadores de targets utilizan tres folds, frente a cuatro de students y teacher OOF histórico. No se atribuyen automáticamente las brechas respecto a esas referencias a la destilación.','',
        '### Calidad probabilística y fidelidad','',
        '| Configuración | Log Loss OOF medio | Brier medio | AP medio | MSE vs teacher | MAE | Pearson | Spearman | KL teacher→student |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in a.itertuples():
        f=fid.loc[fid.configuracion.eq(r.configuracion)].mean(numeric_only=True)
        lines.append(f'| {r.configuracion} | {r.log_loss_oof_media:.9f} | {r.brier_oof_media:.9f} | {r.AP_oof_media:.9f} | {f.mse:.9f} | {f.mae:.9f} | {f.pearson:.6f} | {f.spearman:.6f} | {f.kl_teacher_student:.9f} |')
    lines+=['','Las cifras son medias de métricas de tres modelos individuales, no métricas de una mezcla. MSE/MAE/KL miden aproximación de probabilidades, Spearman aproxima ordenación y AUC/Log Loss/Brier/AP comparan contra etiquetas reales. Mayor fidelidad no garantiza mejor AUC. KL es Bernoulli(teacher OOF) || Bernoulli(student OOF), con clipping 1e-15 solo para logaritmos; MSE, MAE y correlaciones utilizan probabilidades sin recortar.','',
        '### Consistencia descriptiva','']
    for name in ['KD_01_HYBRID','KD_02_PURE']:
        d=pairs.loc[pairs.configuracion.eq(name),'delta_roc_auc']
        lines.append(f'- {name}: Δ medio {d.mean():+.9f}, mediana {d.median():+.9f}, DE descriptiva entre 15 pares {d.std(ddof=1):.9f}; {(d>0).sum()}/15 pares favorables. Mejor/peor Δ: {d.max():+.9f}/{d.min():+.9f}.')
    lines+=['','Los quince pares no son muestras independientes: los folds comparten entrenamiento y las semillas comparten observaciones de evaluación. La DE anterior no es error estándar; no se calculan pruebas ingenuas ni intervalos de no inferioridad. Las métricas por semilla conservan las cinco variaciones de fold, y el resumen separa variación entre semillas de variación entre folds.','',
        '### Poblaciones y convergencia','']
    p=tables['metricas_poblaciones_resumen.csv']
    for name in ['KD_01_HYBRID','KD_02_PURE']:
        d=p.loc[p.configuracion.eq(name)&p.poblacion.ne('General')].sort_values('delta_auc_control_media')
        best=d.iloc[-1];worst=d.iloc[0]
        lines.append(f'- {name}: mayor Δ poblacional frente al control en {best.poblacion} ({best.delta_auc_control_media:+.6f}); menor en {worst.poblacion} ({worst.delta_auc_control_media:+.6f}). Segmentos solapados, descriptivos, sin α específicos.')
    hist=tables['metricas_historiales.csv']
    for name,g in hist.groupby('configuracion',sort=False):
        first=g.loc[g.epoca.eq(1)];last=g.loc[g.epoca.eq(56)]
        lines.append(f'- {name}: BCE real de entrenamiento en modo eval, media época 1→56: {first.BCE_real_ajuste_eval.mean():.6f}→{last.BCE_real_ajuste_eval.mean():.6f}; BCE teacher: {first.BCE_teacher_ajuste_eval.mean():.6f}→{last.BCE_teacher_ajuste_eval.mean():.6f}.')
    lines+=['','La pérdida online efectiva incluye Dropout y pesos que cambian dentro de una época; los otros diagnósticos evalúan el entrenamiento al final de la época, sin Dropout. No se comparan directamente los niveles de objetivos con targets distintos como si fueran el mismo problema. El fold externo no se consulta durante las épocas. Las curvas no autorizan cambiar LR, épocas ni seleccionar otro checkpoint. Las tablas de poblaciones incluyen tamaños, clases y prevalencia, más N1 histórico y teacher como referencias; las diferencias entre segmentos no demuestran causas.','',
        '## Observaciones: costo y compresión','',
        f'La generación inicial de teachers acumuló {teacher["ajuste_total_componentes_s"]:.3f} s de ajuste. Los 45 students acumularon {cost.entrenamiento_con_diagnosticos_s.sum():.3f} s, incluyendo diagnósticos de entrenamiento idénticos en alcance para todos los α. Los tiempos por época separan ajuste y diagnóstico. No se vuelven a entrenar teachers para cada α o student futuro.','']
    structure=read_csv(BENCH/'metricas_estructura.csv');payload=float((structure.modelo_bytes+structure.preprocesador_bytes).sum())
    for name,g in cost.groupby('configuracion',sort=False):
        size=g.modelo_bytes+g.preprocesador_bytes
        lines.append(f'- {name}: 3969 parámetros, payload modelo+preprocesador de {int(size.min())}–{int(size.max())} bytes por modelo individual; reducción de tamaño frente al payload teacher aproximadamente {payload/size.mean():.1f}×. No es aceleración ni ahorro de RAM medido.')
    lines+=['','El benchmark de fase 13 se conserva como referencia computacional histórica, con sus límites de transferencias XGBoost y memoria global NVML. Aquí no se miden latencias/RAM comparables de students ni se construye una frontera de Pareto. Los tamaños no incluyen bibliotecas, CUDA ni entorno.','',
        '## Inferencias e hipótesis pendientes','']
    winner=a.sort_values('auc_cv_media_semillas',ascending=False).iloc[0]
    distilled=a.loc[a.configuracion.ne('KD_00_SUPERVISED')].sort_values('delta_cv_control_media',ascending=False).iloc[0]
    lines.append(f'La mayor media AUC observada corresponde a {winner.configuracion}. El mejor Δ medio de destilación frente al control es {distilled.delta_cv_control_media:+.9f} ({distilled.configuracion}), favorable en {distilled.semillas_mejora_control}/3 semillas. Es evidencia descriptiva de esta prueba fija, no una configuración definitivamente óptima ni un resultado independiente de la investigación histórica.')
    lines+=['','Si la ganancia pareada es estable y la pérdida respecto al teacher se acerca al objetivo de 0.0005, hay motivos para proponer una investigación posterior autorizada. Si no ocurre, una prueba negativa con esta arquitectura y presupuesto no demuestra que la destilación sea inútil. No se inicia búsqueda de hiperparámetros a partir de estas salidas.','',
        'El teacher fue seleccionado sobre desarrollo reutilizado; los teachers internos disponen de menos entrenamiento; las observaciones provienen de un único dataset. La evaluación no es independiente de toda la selección histórica. El umbral 0.0005 es preliminar y no un margen de no inferioridad demostrado. No se abrieron holdout/test de Kaggle, no se modificó SUB_004 ni se realizaron submissions.']
    text='\n'.join(lines)+'\n';(PHASE/'03_conclusiones.md').write_text(text,encoding='utf-8')
    (run/'conclusiones_students.md').write_text(text,encoding='utf-8')
