"""Tablas y diagramas del notebook 01; sin selección o evaluación de students."""
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from contexto import PHASE, COMBINACIONES, CORRESPONDENCIA, load, save, digest, read_csv, rel

def tabla_correspondencias(assignment=None):
    rows=[]
    for outer,targets in sorted(CORRESPONDENCIA.items()):
        for target,teacher in sorted(targets.items()):
            r={'Fold externo':outer,'Fold del target':target,'Teacher':teacher,
               'Folds de ajuste':'+'.join(map(str,COMBINACIONES[teacher]))}
            if assignment is not None:
                r.update({'Observaciones target':int((assignment==target).sum()),
                          'Observaciones teacher':int(np.isin(assignment,COMBINACIONES[teacher]).sum())})
            rows.append(r)
    return pd.DataFrame(rows)

def diagramas(run=None):
    """Un ejemplo muestra los dos usos permitidos de cada teacher de tres folds."""
    fig,ax=plt.subplots(figsize=(14,5));ax.axis('off');ax.set(xlim=(-.02,1.02),ylim=(0,1))
    def box(x,y,w,h,text,color='#e9f1fb'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',facecolor=color,edgecolor='#416384'))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=10)
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=13,color='#416384'))
    box(.02,.42,.19,.20,'F1 + F2 + F3\n~60 % de desarrollo')
    box(.28,.42,.18,.20,'Teacher T123\n7 componentes nuevos')
    box(.54,.69,.16,.15,'Probabilidades F4','#ecf6e9')
    box(.54,.22,.16,.15,'Probabilidades F5','#ecf6e9')
    box(.77,.66,.21,.22,'Contexto externo F5\nTargets F4 para entrenar\nSin F5 en ese student')
    box(.77,.19,.21,.22,'Contexto externo F4\nTargets F5 para entrenar\nSin F4 en ese student')
    arrow((.21,.52),(.28,.52));arrow((.46,.52),(.54,.765));arrow((.46,.52),(.54,.295))
    arrow((.70,.765),(.77,.765));arrow((.70,.295),(.77,.295))
    ax.text(.50,.05,'Se reutiliza T123; las dos salidas se asignan a contextos distintos y nunca se promedian.',ha='center',fontsize=10)
    ax.set_title('Nested cross-fitting con los cinco folds históricos',fontsize=14)
    fig.tight_layout()
    if run is not None:fig.savefig(Path(run)/'01_protocolo_cross_fitting.png',bbox_inches='tight')
    return fig

def documentar(run):
    run=Path(run);start=perf_counter();manifest=load(run/'manifiesto.json');assert manifest['status']=='complete'
    fig=diagramas(run);plt.close(fig)
    target_manifest=load(run/'datasets_destilacion/manifiesto.json');summaries=[]
    fig,axes=plt.subplots(1,5,figsize=(18,3.5),sharex=True,sharey=True)
    for ax,record in zip(axes,target_manifest['contextos']):
        outer=record['outer_fold'];path=run/'datasets_destilacion'/f'externo_F{outer}.csv'
        assert digest(path)==record['sha256'];d=read_csv(path)
        for label,color in [(0,'#bb6e54'),(1,'#4877a0')]:
            p=d.loc[d.RECARGA.eq(label),'p_teacher']
            ax.hist(p,bins=np.linspace(0,1,31),density=True,histtype='step',color=color,label=f'RECARGA={label}')
            summaries.append({'outer_fold':outer,'RECARGA':label,'observaciones':len(p),
                'media_p_teacher':float(p.mean()),'desviacion_p_teacher':float(p.std(ddof=1)),
                'minimo':float(p.min()),'maximo':float(p.max())})
        ax.set(title=f'Externo F{outer}',xlabel='Probabilidad teacher');ax.legend(fontsize=8)
    axes[0].set_ylabel('Densidad dentro de cada clase');fig.tight_layout()
    fig.savefig(run/'02_distribucion_soft_targets.png',bbox_inches='tight');plt.close(fig)
    summary=pd.DataFrame(summaries);summary.to_csv(run/'metricas_distribucion_targets.csv',index=False)
    mapping=tabla_correspondencias();mapping.to_csv(run/'metricas_correspondencia_contextos.csv',index=False)
    timing=[]
    for t in COMBINACIONES:
        r=load(run/'teachers'/t/'inferencia.json')
        timing.append({'teacher':t,'inferencia_con_recarga_s':sum(v['inferencia_con_carga_s'] for v in r['inferencia']),
            'QA_recarga_s':sum(v['verificacion_recarga_s'] for v in r['inferencia']),'blending_s':r['blending_s']})
    timing=pd.DataFrame(timing);timing.to_csv(run/'metricas_inferencia_teachers.csv',index=False)
    fits=read_csv(run/'metricas_ajustes_teachers.csv');train_seconds=float(fits.ajuste_s.sum())
    inference_seconds=float(timing.inferencia_con_recarga_s.sum());qa_seconds=float(timing.QA_recarga_s.sum())
    text=f'''# Fase 14 — Knowledge Distillation: conclusiones

## Estado del notebook 01

Se completó la generación de soft targets en `{rel(run)}`. Se entrenaron **10 teachers internos y 70 componentes** sobre combinaciones de tres folds históricos. Se generaron **5 datasets de destilación**, con **468 172 registros en total**: cada observación de desarrollo aparece en cuatro contextos, una vez por contexto en el que corresponde al entrenamiento externo.

Cada target procede de un teacher que excluyó tanto el fold del cliente como el fold externo reservado. Se verificaron conjuntos explícitos de IDs e índices, orden, etiquetas, preprocesadores locales a tres folds, probabilidades, hashes y recarga de modelos. No se utilizaron los modelos definitivos de SUB_004 para producir targets; solo se recuperó su configuración. No se abrieron holdout local ni test de Kaggle.

## Costos observados de generación

- Ajustes de componentes: **{train_seconds:.3f} s** acumulados.
- Inferencia para targets, incluyendo recarga y preprocesamiento: **{inference_seconds:.3f} s**.
- Verificación independiente mediante segunda recarga: **{qa_seconds:.3f} s**.
- Construcción de contextos de la última invocación: **{manifest['construir_contextos_esta_invocacion_s']:.3f} s**.
- Tiempo de la última invocación del ejecutor: **{manifest['tiempo_invocacion_s']:.3f} s**, incluyendo carga, controles, ajustes pendientes y auditoría.

Las sumas históricas de componentes cubren los diez teachers, incluso si se reanudó la ejecución. El tiempo de la última invocación no se confunde con el costo total de múltiples sesiones. Los tiempos de inferencia aquí no son latencias residentes comparables con el benchmark exhaustivo de fase 13. La generación y auditoría de tablas/gráficos se registran aparte. Estos costos iniciales no deberán repetirse para probar los tres α del student.

## Alcance de estas observaciones

La distribución de probabilidades frente a etiquetas es descriptiva. No se seleccionaron teachers, épocas, pesos o configuraciones por esas salidas. Los cuatro targets potenciales de un cliente no se consolidan en una columna OOF: pertenecen a entrenamientos externos diferentes.

Los teachers internos entrenan con aproximadamente 60 % de desarrollo; los students entrenarán con 80 % y el teacher OOF histórico de referencia utilizó 80 %. Las épocas 56/55 y semilla neuronal 20001 se trasladan sin optimización. Estas diferencias de tamaño y las decisiones históricas sobre desarrollo reutilizado limitan interpretaciones causales posteriores.

## Prueba de concepto del student pendiente

Todavía no hay resultados de α=0, 0.5 o 1, ni evidencia de mejora predictiva, fidelidad, estabilidad, compresión de un student entrenado o cambios de convergencia. Esas preguntas se resolverán en el notebook 02, que se preparará y avisará antes de su ejecución manual. No se presenta una latencia o ahorro de RAM de students sin mediciones comparables.

Se conserva como criterio exploratorio una pérdida de AUC CV ≤0.0005 respecto al teacher, no como margen de no inferioridad estadísticamente demostrado. La optimización posterior de destilación queda fuera de esta prueba de concepto.
'''
    (PHASE/'03_conclusiones.md').write_text(text,encoding='utf-8');(run/'conclusiones_soft_targets.md').write_text(text,encoding='utf-8')
    manifest['reporte_s']=perf_counter()-start
    manifest['artifact_hashes']={p.relative_to(run).as_posix():digest(p) for p in run.rglob('*') if p.is_file()
        and p.name!='manifiesto.json' and p.suffix not in ('.pt','.joblib','.csv','.npz')}
    # Los archivos pesados tienen huellas en recibos y manifiestos específicos; no se duplican.
    manifest['datasets_manifest_sha256']=digest(run/'datasets_destilacion/manifiesto.json')
    manifest['indices_canonicos_sha256']=digest(run/'indices_canonicos.csv')
    save(run/'manifiesto.json',manifest)
    return summary,timing
