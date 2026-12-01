"""Evaluación descriptiva de W00300; ningún resultado cambia la configuración."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss,average_precision_score,roc_curve,precision_recall_curve
from preparacion_sub004 import ROOT,PHASE,SUB,PARENT,WEIGHTS,manifest,configuration,load_json,save_json,digest,rel
from diagnostico_features import populations
from metricas_oof import metricas_segmento,descomponer_auc


def metrics(y,p):
    auc=float(roc_auc_score(y,p))
    return {'roc_auc':auc,'gini':2*auc-1,'log_loss':float(log_loss(y,p,labels=[0,1])),
        'brier_score':float(brier_score_loss(y,p)),'average_precision':float(average_precision_score(y,p))}


def intervals(y,p,seed,replicates=500):
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    if min(len(pos),len(neg))<30:return {'bootstrap_status':'No calculado: menos de 30 casos de alguna clase.'}
    rng=np.random.default_rng(seed);values=[];eps=np.finfo(np.float64).eps;clip=np.clip(p,eps,1-eps)
    loss=-(y*np.log(clip)+(1-y)*np.log1p(-clip));brier=(y-p)**2
    for _ in range(replicates):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        values.append([roc_auc_score(y[ix],p[ix]),loss[ix].mean(),brier[ix].mean()])
    ci=np.quantile(np.array(values),[.025,.975],axis=0)
    return {'bootstrap_status':'500 réplicas estratificadas; IC percentil 95 %, condicional a predicciones y prevalencia.',
        **{name+'_'+bound:float(ci[i,j]) for j,name in enumerate(['roc_auc','log_loss','brier_score']) for i,bound in enumerate(['low','high'])}}


def historical(holdout):
    rows=[]
    one=load_json(ROOT/'99_Submissions/SUB_001/metrics.json')
    rows.append({'id':'SUB_001','roc_auc':one['holdout_auc'],'log_loss':np.nan,'brier_score':np.nan,
        'nota':'AUC histórico; sin reconstrucción de modelos ni métricas faltantes.'})
    two=load_json(ROOT/'99_Submissions/SUB_002/metrics.json')
    for row in two['test_results']:
        rows.append({'id':'SUB_002_'+row['configuration'],'roc_auc':row['test_auc'],'log_loss':row['test_log_loss'],
            'brier_score':row['test_brier'],'nota':'Selección histórica sobre el mismo holdout.'})
    three=load_json(ROOT/'99_Submissions/SUB_003/metrics.json')
    saved=pd.read_csv(ROOT/'99_Submissions/SUB_003/test_predictions.csv',float_precision='round_trip')
    for col in ['ID','RECARGA']:np.testing.assert_array_equal(saved[col],holdout[col])
    measured=metrics(holdout.RECARGA.to_numpy(),saved.ENSEMBLE_85_15.to_numpy());record=three['results']['SUB_003_85_15']
    for k,alias in [('roc_auc','auc'),('log_loss','log_loss'),('brier_score','brier')]:assert abs(measured[k]-record[alias])<1e-12
    rows.append({'id':'SUB_003_85_15',**measured,'nota':'OOF/modelos originales y épocas diferentes; comparación descriptiva.'})
    return pd.DataFrame(rows)


def table_md(frame,cols):
    def value(v):
        if pd.isna(v):return 'No disponible'
        if isinstance(v,(float,np.floating)):return f'{v:.9f}'
        return str(v)
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|',
        *['| '+' | '.join(value(r[c]) for c in cols)+' |' for _,r in frame.iterrows()]])


def evaluate(out,train,holdout,pred,receipts):
    y=holdout.RECARGA.to_numpy();p=pred.W00300.to_numpy();rows=[]
    for alias in [*WEIGHTS,'W00300']:rows.append({'id':alias,**metrics(y,pred[alias].to_numpy())})
    general=pd.DataFrame(rows);general.to_csv(out/'comparacion_general.csv',index=False,float_format='%.17g')
    masks=populations(holdout);peak=np.isclose(holdout.SEGUNDOS_TRAFICO_ANTERIOR,28938.672875,atol=1e-6,rtol=0)
    masks.update({'Pico llamadas anteriores':peak,'Fuera del pico':~peak});segments=[]
    for i,(name,mask) in enumerate(masks.items()):
        mask=np.asarray(mask,dtype=bool);r=metricas_segmento(pd.DataFrame({'RECARGA':y[mask],'probabilidad':p[mask]}),name)
        segments.append({k:r[k] for k in ['segmento','n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','estado']}|intervals(y[mask],p[mask],428004+i))
        print('Diagnóstico bootstrap:',name,flush=True)
    seg=pd.DataFrame(segments);seg.to_csv(out/'metricas_por_segmento.csv',index=False,float_format='%.17g')
    pm=load_json(PARENT/'manifiesto.json');oof_path=PARENT/'metricas_por_segmento.csv';assert digest(oof_path)==pm['artifact_hashes'][oof_path.name]
    oof=pd.read_csv(oof_path);oof=oof.loc[oof.id.eq('W00300')]
    comparison=seg.merge(oof,on='segmento',suffixes=('_holdout','_oof'))
    for metric in ['roc_auc','log_loss','brier_score']:comparison['delta_'+metric]=comparison[metric+'_holdout']-comparison[metric+'_oof']
    comparison.to_csv(out/'metricas_comparacion_oof.csv',index=False,float_format='%.17g')
    history=historical(holdout);history.to_csv(out/'metricas_referencias_historicas.csv',index=False,float_format='%.17g')
    families={'CAT':['C1','C2','C3'],'XGB':['X1'],'LGB':['L1'],'MLP':['N1','N2']};contributions=[]
    weights={k:float(__import__('fractions').Fraction(v)) for k,v in WEIGHTS.items()}
    for family,aliases in families.items():
        keep=[a for a in WEIGHTS if a not in aliases];total=sum(weights[a] for a in keep)
        reduced=sum(weights[a]*pred[a].to_numpy() for a in keep)/total;m=metrics(y,reduced)
        contributions.append({'familia_excluida':family,**m,'delta_auc_aporte_descriptivo':metrics(y,p)['roc_auc']-m['roc_auc'],
            'regla':'Excluir familia y renormalizar; diagnóstico, no candidato para selección.'})
    pd.DataFrame(contributions).to_csv(out/'metricas_aportes_familias.csv',index=False,float_format='%.17g')
    pd.DataFrame([{k:v for k,v in r.items() if k not in ['artifact_hashes','warnings']} for r in receipts]).to_csv(out/'metricas_entrenamiento.csv',index=False)
    frame=holdout[['RECARGA','ANTIG']].copy();frame['probabilidad']=p
    frame['antig_grupo']=np.select([frame.ANTIG.le(3),frame.ANTIG.le(12)],['Nuevos','Medios'],default='Antiguos')
    pairs,dec=descomponer_auc(frame,'antig_grupo','Antigüedad');dec.to_csv(out/'metricas_descomposicion_auc.csv',index=False);pairs.to_csv(out/'metricas_pares_auc.csv',index=False)
    plots(out,y,p)
    result={'status':'evaluated_without_selection','rows':len(holdout),'positives':int(y.sum()),'negatives':int((y==0).sum()),
        'ensemble':metrics(y,p),'local_fit_count':7,'independent_final_evaluation':False,
        'configuration_changed_after_holdout':False,'auc_gate':None,'proceed_to_final_refit':True}
    save_json(out/'resumen_evaluacion.json',result)
    summary=table_md(general,['id','roc_auc','gini','log_loss','brier_score','average_precision'])
    historical_table=table_md(history,['id','roc_auc','log_loss','brier_score'])
    population_table=table_md(seg,['segmento','n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','roc_auc_low','roc_auc_high'])
    current=result['ensemble'];prior=float(history.loc[history.id.eq('SUB_003_85_15'),'roc_auc'].iloc[0])
    doc=f'''# Conclusiones — evaluación local final de W00300

**Estado: evaluación completada y documentada antes del reajuste final.** Configuración W00300 congelada con SHA-256 `{manifest()['configuration_sha256']}` antes del primer acceso al holdout. Se entrenaron siete componentes desde cero sobre 117 043 registros y se evaluaron 29 261 registros distintos. No se seleccionaron pesos, épocas, semillas, features o parámetros con estos resultados.

## Resultado y componentes

{summary}

El ensemble obtiene AUC **{current['roc_auc']:.12f}**, Gini **{current['gini']:.12f}**, Log Loss **{current['log_loss']:.12f}**, Brier **{current['brier_score']:.12f}** y AP **{current['average_precision']:.12f}**. La referencia de AP positiva es la prevalencia, **{y.mean():.6f}**. El AUC no depende de un umbral de clasificación.

## Referencias y alcance

{historical_table}

La diferencia de AUC frente a SUB_003 es **{current['roc_auc']-prior:+.12f}**. Es una comparación descriptiva sobre el mismo holdout con métodos, representaciones y ajustes distintos; no una prueba de superioridad independiente. No se reentrenaron modelos históricos para reconstruir resultados faltantes.

En desarrollo se registraron AUC CV **0.920350647439**, AUC OOF agrupado **0.920322733391**, Log Loss **0.257417598859** y Brier **0.073874382217**. El delta de AUC local respecto al agrupado es **{current['roc_auc']-.920322733391:+.12f}**. Las tablas de comparación OOF por población conservan métricas, tamaños y prevalencias de ambas muestras.

## Poblaciones e intervalos

{population_table}

Se conservan antigüedad (nuevos ≤3; medios >3 y ≤12; antiguos >12), EDAD=80, otras edades, seis cruces y pico/no pico (28938.672875 segundos, atol=1e-6 y rtol=0). Los IC percentiles usan 500 réplicas estratificadas, semilla registrada y al menos 30 positivos/negativos. Son condicionales a predicciones y prevalencia observadas: no incluyen variación de entrenamiento ni selección y no constituyen intervalos de rendimiento externo del proceso completo. Las poblaciones se solapan; sus diferencias no se suman al delta global.

## Diagnósticos e interpretación

Las curvas ROC, PR, calibración por deciles y distribución de probabilidades están persistidas. Los cuatro contrastes de familias excluyen una familia y renormalizan los pesos restantes únicamente para describir aportes; no son candidatas ni autorizan cambiar W00300. La descomposición de antigüedad distingue discriminación dentro y entre grupos.

**Observación:** las métricas locales y OOF difieren. **Inferencias posibles:** variación muestral y entrenamiento local con aproximadamente 25 % más filas que cada modelo OOF pueden contribuir. **Hipótesis:** diferencias de composición poblacional o distribución también podrían influir; las prevalencias y métricas no identifican una causa. La selección reiterada sobre OOF puede generar optimismo y tampoco se cuantifica causalmente aquí.

El holdout fue consultado en SUB_001–003 y el EDA inicial examinó el train original completo. Esta evaluación no es una prueba completamente independiente del proceso de investigación. Los bootstrap y la mejora o deterioro observados no eliminan esa exposición.

Las redes usan 56/55 épocas y semilla 20001, con imputadores/escaladores nuevos en desarrollo. Trasladar medianas de épocas históricas a muestras mayores es una heurística congelada, sin garantía de optimalidad. No hubo early stopping ni selección interna adicional.

## Cierre y reajuste autorizado

El resultado se documenta sin modificar la configuración. La preparación continúa con siete modelos nuevos sobre las 146 304 filas etiquetadas, independientemente del AUC local. Solo un error técnico, de integridad, formato o evidencia concreta de leakage detendría esa preparación. El acceso al train completo y test de Kaggle se realiza después de este cierre. Los modelos locales no se reutilizan como modelos definitivos.

Los tiempos y controles se encuentran en [la ejecución]({rel(out).replace('12_Evaluacion_final/','')}/), junto con métricas por componente, recargas, bootstrap, gráficos y comparación OOF. El cierre previo al reajuste se conserva además como copia inmutable en esa carpeta. La documentación de SUB_004 registra por separado el estado final; no se envía automáticamente ni se cambia el baseline operativo.
'''
    (PHASE/'02_conclusiones_evaluacion.md').write_text(doc,encoding='utf-8')


def plots(out,y,p):
    folder=out/'graficos';folder.mkdir(exist_ok=True)
    def finish(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=150,bbox_inches='tight');plt.close(fig)
    fpr,tpr,_=roc_curve(y,p);fig,ax=plt.subplots();ax.plot(fpr,tpr,label=f'AUC={roc_auc_score(y,p):.6f}');ax.plot([0,1],[0,1],ls='--',color='gray');ax.set(xlabel='FPR',ylabel='TPR');ax.legend();finish(fig,'01_roc.png')
    precision,recall,_=precision_recall_curve(y,p);fig,ax=plt.subplots();ax.plot(recall,precision,label=f'AP={average_precision_score(y,p):.6f}');ax.axhline(y.mean(),ls='--',color='gray',label='Prevalencia');ax.set(xlabel='Recall',ylabel='Precision');ax.legend();finish(fig,'02_precision_recall.png')
    observed,predicted=calibration_curve(y,p,n_bins=10,strategy='quantile');pd.DataFrame({'probabilidad_media':predicted,'fraccion_positiva':observed}).to_csv(out/'metricas_calibracion.csv',index=False)
    fig,ax=plt.subplots();ax.plot(predicted,observed,marker='o');ax.plot([0,1],[0,1],ls='--',color='gray');ax.set(xlabel='Probabilidad media',ylabel='Frecuencia observada');finish(fig,'03_calibracion.png')
    fig,ax=plt.subplots()
    for label in [0,1]:ax.hist(p[y==label],bins=40,density=True,alpha=.5,label=f'RECARGA={label}')
    ax.legend();ax.set(xlabel='Probabilidad predicha',ylabel='Densidad');finish(fig,'04_probabilidades.png')


def submission_readme():
    m=manifest();out=ROOT/m['evaluation_run'];r=load_json(out/'resumen_evaluacion.json')
    local=pd.read_csv(out/'metricas_entrenamiento.csv');final=[]
    for c in configuration()['components']:
        record=load_json(SUB/'modelos'/c['alias']/'resultado.json');final.append({'alias':c['alias'],'scope':'final','fit_seconds':record['fit_seconds'],'training_rows':record['training_rows']})
    pd.DataFrame(final).to_csv(SUB/'metricas_entrenamiento.csv',index=False)
    text=f'''# SUB_004 — ensemble multibooster definitivo

**Estado: preparada, pendiente de envío manual.** No se envió a Kaggle y no se cambia el baseline operativo. La investigación y optimización están cerradas.

Configuración **W00300**: `(C1+C2+C3)/8 + X1/5 + L1/5 + 9*(N1+N2)/80`. Pesos, parámetros y procedencia están en [configuracion_final.json](configuracion_final.json); su copia es idéntica al JSON congelado de fase 11, SHA-256 `{m['configuration_sha256']}`. Sus antiguos flags de autorización describen la fase 11; la autorización actual de evaluación/reajuste y prohibición de envío constan en el plan congelado de fase 12.

El holdout obtuvo AUC **{r['ensemble']['roc_auc']:.12f}**, Log Loss **{r['ensemble']['log_loss']:.12f}** y Brier **{r['ensemble']['brier_score']:.12f}**. La evaluación no es completamente independiente: hubo exposición histórica al holdout y el EDA inicial examinó todo el train. Véanse las [conclusiones locales](../../12_Evaluacion_final/02_conclusiones_evaluacion.md).

Se ajustaron siete modelos locales sobre 117 043 filas y **siete modelos definitivos nuevos** sobre 146 304 filas. No se reutilizaron modelos CV/locales ni se ajustó nada con el test oficial. Las redes conservan 56/55 épocas, semilla 20001 y preprocesadores nuevos, con la limitación heurística de trasladar épocas a muestras mayores.

Tiempo de ajuste local acumulado: **{local.fit_seconds.sum():.3f} s**. Ajuste final acumulado: **{sum(v['fit_seconds'] for v in final):.3f} s**. Los tiempos de inferencia, dispositivos, versiones, recargas y huellas quedan en métricas/comprobantes y manifiesto. XGBoost y MLP usan CUDA; CatBoost/LightGBM CPU.

El archivo local [submission.csv](submission.csv) contiene exactamente `ID,RECARGA`, **62 702 filas**, IDs únicos y orden del ejemplo oficial, probabilidades float64 sin umbral, redondeo artificial o calibración. SHA-256: `{digest(SUB/'submission.csv')}`. Se recargó el CSV y se verificó la fórmula. Los modelos y transformadores definitivos están en `modelos/`; las predicciones de componentes son locales y excluidas de Git. La verificación final recarga los siete componentes y reproduce la submission dentro de las tolerancias históricas.

[Controles de datos](controles_datos.json) prueban unión exacta de train/holdout, test oficial idéntico a val y ausencia de IDs compartidos entre entrenamiento y test. Los artefactos históricos se conservan íntegros. El [manifiesto](manifiesto.json) registra procedencia, huellas y estado. No hay script de envío automático; Kaggle requiere autorización posterior.
'''
    (SUB/'README.md').write_text(text,encoding='utf-8')
