"""Orquestación, tablas y visualizaciones del benchmark del teacher congelado."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from motor import Configuracion, guardar, entorno, subproceso, resumir
from teacher import (ROOT, SUB, huella, cargar_json, configurar, verificar_integridad,
                     leer_desarrollo, snapshot, estructura, historia, verificar_predicciones)

PHASE=ROOT/'13_Benchmark_computacional'
REFERENCIAS={'AUC CV':.920350647439,'AUC OOF agrupado':.920322733,
             'AUC holdout':.925073841319,'Log Loss holdout':.250861756509,'Brier holdout':.072034772249}

def preparar(config=None):
    config=config or Configuracion();configurar(config)
    out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('TEACHER_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    guardar(out/'configuracion.json',asdict(config));guardar(out/'entorno.json',entorno())
    cfg,checks=verificar_integridad();guardar(out/'teacher_congelado.json',cfg)
    guardar(out/'integridad_inicial.json',checks);guardar(out/'proteccion_SUB004.json',snapshot())
    data=leer_desarrollo(config);data[['ID']].to_csv(out/'ids_benchmark.csv',index=False)
    guardar(out/'datos_benchmark.json',{'fuente':'00_data/split_80_20/train.csv',
        'sha256_fuente':huella(ROOT/'00_data/split_80_20/train.csv'),
        'filas':len(data),'semilla_permutacion':config.semilla,
        'huella_ids_ordenados':huella(out/'ids_benchmark.csv'),
        'politica_batches':'Prefijos constantes de la misma permutación de todo desarrollo',
        'columnas_leidas':['ID',*list(data.drop(columns='ID').columns)],
        'etiquetas_leidas':False,'holdout_abierto':False,'test_Kaggle_abierto':False})
    estructura().to_csv(out/'metricas_estructura.csv',index=False)
    hist,research=historia();hist.to_csv(out/'metricas_entrenamiento_historico.csv',index=False)
    research.to_csv(out/'metricas_investigacion_parcial.csv',index=False)
    pd.DataFrame(REFERENCIAS.items(),columns=['Metrica','Valor']).to_csv(out/'metricas_referencias_historicas.csv',index=False)
    with warnings.catch_warnings(record=True) as avisos:
        validacion=verificar_predicciones(data,config)
    validacion.to_csv(out/'metricas_equivalencia.csv',index=False)
    guardar(out/'avisos_verificacion.json',sorted(set(str(a.message) for a in avisos)))
    del data;gc.collect();torch.cuda.empty_cache()
    guardar(out/'manifiesto.json',{'status':'preparado','id_teacher':'W00300',
        'inicio_utc':datetime.now(timezone.utc).isoformat(),'investigacion':'posterior al concurso',
        'configuracion_sha256':huella(out/'configuracion.json'),'entrenamientos_nuevos':0,
        'source_hashes':{p.relative_to(ROOT).as_posix():huella(p) for p in (PHASE/'soporte').glob('*.py')},
        'implementacion_features_sha256':huella(ROOT/'10_Feature_engineering/soporte/feature_engineering.py'),
        'teacher_config_sha256':huella(SUB/'configuracion_final.json')})
    return out

def ejecutar(out):
    """Dos procesos temporales y 16 procesos de memoria, ejecutados secuencialmente."""
    out=Path(out);config=Configuracion(**cargar_json(out/'configuracion.json'))
    for escenario in config.escenarios:
        print('Midiendo latencia:',escenario,flush=True);subproceso('tiempos',out,escenario)
    for escenario in config.escenarios:
        for objetivo in ['C1','C2','C3','X1','L1','N1','N2','W00300']:
            print('Midiendo memoria aislada:',escenario,objetivo,flush=True)
            subproceso('memoria',out,escenario,objetivo)
    tiempos=pd.concat([pd.read_csv(out/f'mediciones_{s}.csv') for s in config.escenarios],ignore_index=True)
    tiempos.to_csv(out/'metricas_mediciones_individuales.csv',index=False)
    resumen=resumir(tiempos);resumen.to_csv(out/'metricas_resumen.csv',index=False)
    memoria=pd.concat([pd.read_csv(p) for p in out.glob('memoria_*.csv')],ignore_index=True)
    memoria.to_csv(out/'metricas_memoria.csv',index=False)
    muestras=pd.concat([pd.read_csv(p) for p in out.glob('muestras_memoria_*.csv')],ignore_index=True)
    muestras.to_csv(out/'metricas_muestras_memoria.csv',index=False)
    carga=pd.concat([pd.read_csv(out/f'carga_{s}.csv') for s in config.escenarios],ignore_index=True)
    carga.to_csv(out/'metricas_carga.csv',index=False)
    # Estructura factorial requerida y número mínimo de repeticiones por caso/etapa.
    for s in config.escenarios:
        d=resumen.loc[resumen.escenario.eq(s)&resumen.etapa.eq('extremo_a_extremo')]
        assert len(d)==8*7
        assert set(d.batch)=={1,32,128,512,1024,8192,117043}
    assert (resumen.repeticiones==resumen.batch.map(config.repeticiones_para)).all()
    assert len(memoria)==2*8*7 and memoria.pid.nunique()==16
    before=cargar_json(out/'proteccion_SUB004.json');assert snapshot()==before
    generar_graficos(out,resumen,memoria)
    documentar(out,resumen,memoria)
    manifest=cargar_json(out/'manifiesto.json')
    manifest.update(status='complete',fin_utc=datetime.now(timezone.utc).isoformat(),
        mediciones_temporales=len(tiempos),procesos_memoria=16,
        controles={'originales_SUB004_intactos':True,'integridad_modelos':True,'configuracion_factorial':True,
        'datos_reproducibles':True,'nuevos_entrenamientos':0,'etiquetas_reservadas_consultadas':False,
        'sincronizacion':'torch.cuda.synchronize antes/después del reloj en Hibrido; CPU síncrona',
        'cuatro_esquemas_unicos':True,'preprocesamiento_MLP_compartido_por_hash':True})
    manifest['artifact_hashes']={p.name:huella(p) for p in out.iterdir() if p.is_file() and p.name!='manifiesto.json'}
    guardar(out/'manifiesto.json',manifest)
    return resumen,memoria

def generar_graficos(out,resumen,memoria):
    plt.rcParams.update({'figure.dpi':120})
    estructura=pd.read_csv(out/'metricas_estructura.csv');e2e=resumen.query("etapa=='extremo_a_extremo'")
    def save(fig,name):fig.tight_layout();fig.savefig(out/name,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(estructura.componente,(estructura.modelo_bytes+estructura.preprocesador_bytes)/2**20)
    ax.set(ylabel='MiB serializados',title='Modelos y preprocesadores persistidos');save(fig,'01_tamano.png')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for s,g in e2e.query("objetivo=='W00300'").groupby('escenario'):
        g=g.sort_values('batch');axes[0].plot(g.batch,g.mediana_s*1000,'o-',label=s)
        axes[1].plot(g.batch,g.observaciones_s,'o-',label=s)
    for ax in axes:ax.set_xscale('log');ax.set_yscale('log');ax.legend();ax.set_xlabel('Observaciones por batch')
    axes[0].set(ylabel='Latencia mediana (ms)',title='Teacher: pipeline completo')
    axes[1].set(ylabel='Observaciones/s',title='Throughput del teacher');save(fig,'02_latencia_throughput.png')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,n in zip(axes,[1,117043]):
        p=e2e.loc[e2e.batch.eq(n)].pivot(index='objetivo',columns='escenario',values='mediana_s')*1000
        p.plot.bar(ax=ax,logy=True);ax.set(title=f'Pipeline por componente · batch {n}',ylabel='Mediana (ms)',xlabel='')
    save(fig,'03_componentes_cpu_gpu.png')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,n in zip(axes,[1,117043]):
        d=resumen.loc[resumen.objetivo.eq('W00300')&resumen.batch.eq(n)&resumen.etapa.ne('extremo_a_extremo')]
        p=d.pivot(index='etapa',columns='escenario',values='mediana_s')*1000
        p.plot.barh(ax=ax,logx=True);ax.set(title=f'Etapas aisladas · batch {n}',xlabel='Mediana (ms)',ylabel='')
    save(fig,'04_etapas.png')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    d=memoria.loc[memoria.objetivo.eq('W00300')]
    for s,g in d.groupby('escenario'):
        g=g.sort_values('batch');axes[0].plot(g.batch,g.pico_rss/2**20,'o-',label=s)
        if s=='Hibrido':
            axes[1].plot(g.batch,g.torch_pico_asignada/2**20,'o-',label='PyTorch asignada')
            axes[1].plot(g.batch,g.torch_pico_reservada/2**20,'o-',label='PyTorch reservada')
            if g.gpu_total_pico.notna().any():axes[1].plot(g.batch,g.gpu_total_pico/2**20,'o-',label='GPU total observada (NVML)')
    for ax in axes:ax.set_xscale('log');ax.set_xlabel('Observaciones por batch');ax.legend()
    axes[0].set(ylabel='MiB de RSS del proceso',title='Pico de RAM observado · teacher')
    axes[1].set(ylabel='MiB',title='VRAM: contadores con coberturas distintas');save(fig,'05_memoria.png')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,s in zip(axes,['CPU','Hibrido']):
        d=resumen.loc[resumen.escenario.eq(s)&resumen.batch.eq(117043)&resumen.objetivo.ne('W00300')&resumen.etapa.eq('inferencia_API_inclusiva')]
        ax.bar(d.objetivo,100*d.mediana_s/d.mediana_s.sum());ax.set(title=s,ylabel='% de suma de llamadas individuales')
    save(fig,'06_participacion_componentes.png')
    # El denominador de participación es explícito; no es una atribución causal del E2E.
    rows=[]
    for s in ['CPU','Hibrido']:
        for n in [1,32,128,512,1024,8192,117043]:
            d=resumen.loc[resumen.escenario.eq(s)&resumen.batch.eq(n)&resumen.objetivo.ne('W00300')&resumen.etapa.eq('inferencia_API_inclusiva')]
            total=d.mediana_s.sum()
            for r in d.itertuples():rows.append(dict(escenario=s,batch=n,componente=r.objetivo,participacion_suma_APIs=r.mediana_s/total))
    pd.DataFrame(rows).to_csv(out/'metricas_participacion.csv',index=False)

def documentar(out,resumen,memoria):
    """Documento retrospectivo alimentado solo por mediciones y referencias registradas."""
    s=pd.read_csv(out/'metricas_estructura.csv');h=pd.read_csv(out/'metricas_entrenamiento_historico.csv')
    e=resumen.query("objetivo=='W00300' and etapa=='extremo_a_extremo'")
    payload=int((s.modelo_bytes+s.preprocesador_bytes).sum())
    files=[SUB/'configuracion_final.json',PHASE/'soporte/teacher.py',PHASE/'soporte/motor.py',
           ROOT/'10_Feature_engineering/soporte/feature_engineering.py',ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py']
    pipeline=payload+sum(p.stat().st_size for p in files)
    guardar(out/'tamano_pipeline.json',{'modelos_y_preprocesadores_bytes':payload,
        'pipeline_con_config_y_codigo_bytes':pipeline,'codigo_contado':[p.relative_to(ROOT).as_posix() for p in files],
        'bibliotecas_entorno_excluidas':True,'CSV_entrenamiento_predicciones_excluidos':True,
        'preprocesadores_duplicados_en_disco':True})
    lines=['# Fase 13 — Conclusiones del benchmark computacional', '',
        'Esta fase inaugura la línea de investigación posterior al concurso. Se caracteriza el teacher W00300 congelado; no se entrena ni destila ningún modelo.',
        '',f'Ejecución: `{out.relative_to(ROOT).as_posix()}`. Se usan los 117 043 registros de desarrollo, permutados con semilla 130042 y sin leer RECARGA. Los batches son prefijos de esa permutación.',
        '', '## Observaciones: tamaño y estructura','',
        f'Los siete modelos y los dos archivos de preprocesamiento ocupan **{payload:,} bytes ({payload/2**20:.3f} MiB)**. El pipeline persistido, incluida configuración y código propio necesario, ocupa **{pipeline:,} bytes ({pipeline/2**20:.3f} MiB)**. Se excluyen Python, bibliotecas nativas, CUDA, datos, predicciones, recibos y registros de investigación; no es el tamaño de un contenedor desplegable.',
        '', 'XGBoost contiene 1500 árboles; los tres CatBoost tienen 600 cada uno y LightGBM 300. Cada red tiene 3969 parámetros entrenables. Los nodos de CatBoost son el árbol binario expandido equivalente: su almacenamiento real aprovecha árboles simétricos. Parámetros neuronales y nodos no son unidades equivalentes.',
        '', '## Observaciones: latencia y throughput','',
        '| Escenario | Batch | Mediana (ms) | p95 (ms) | Observaciones/s | µs/observación |',
        '|---|---:|---:|---:|---:|---:|']
    for r in e.sort_values(['escenario','batch']).itertuples():
        lines.append(f'| {r.escenario} | {r.batch} | {r.mediana_s*1000:.4f} | {r.p95_s*1000:.4f} | {r.observaciones_s:.1f} | {r.segundos_observacion*1e6:.4f} |')
    lines += ['', 'Las cifras son tiempos de pared síncronos con modelos residentes, un proceso, llamadas secuenciales y cuatro hilos por biblioteca. No representan un servicio bajo concurrencia o una prueba de carga. Hay cinco calentamientos por operación y 30 repeticiones hasta 1024, diez desde 8192. p95 y p99, especialmente con diez datos, son estimaciones poco precisas. El throughput es batch/mediana; no es la media de throughputs individuales.',
        '', '## Observaciones e inferencias: etapas y componentes','']
    for scenario in ['CPU','Hibrido']:
        for n in [1,117043]:
            t=float(e.loc[e.escenario.eq(scenario)&e.batch.eq(n),'mediana_s'].iloc[0])
            d=resumen.loc[resumen.escenario.eq(scenario)&resumen.batch.eq(n)&resumen.objetivo.eq('W00300')]
            fe=float(d.loc[d.etapa.eq('caracteristicas'),'mediana_s'].iloc[0])
            comp=resumen.loc[resumen.escenario.eq(scenario)&resumen.batch.eq(n)&resumen.objetivo.ne('W00300')&resumen.etapa.eq('inferencia_API_inclusiva')].sort_values('mediana_s',ascending=False)
            top=comp.iloc[0]
            lines.append(f'- {scenario}, batch {n}: características {fe*1000:.4f} ms; razón respecto al E2E {100*fe/t:.2f} %. Mayor llamada individual: {top.objetivo}, {top.mediana_s*1000:.4f} ms ({100*top.mediana_s/comp.mediana_s.sum():.1f} % de la suma de APIs individuales).')
    lines += ['', 'Las etapas se miden por separado sobre entradas preparadas: sus medianas no tienen por qué sumar el E2E. La razón FE/E2E es descriptiva, no una descomposición causal. El E2E construye cuatro representaciones una vez; F06 sirve a C3 y L1, F04+F06 a C1 y C2. Las redes comparten el preprocesamiento y tensor de entrada porque los preprocesadores persistidos tienen idéntico SHA-256. Las predicciones de cada red siguen siendo distintas.',
        '', 'En XGBoost la API recibe Pandas en CPU y usa el predictor del dispositivo seleccionado. En híbrido hay fallback documentado a DMatrix: conversiones, transferencias internas y devolución CPU quedan dentro de `inferencia_API_inclusiva`. No se publica un tiempo puro de cómputo CUDA ni un H2D separado para X1. Los H2D/D2H explícitos corresponden a PyTorch; en salida_host también se incluyen conversiones float64 de los otros modelos. No hay CuPy en el entorno y no se instala. La comparación caracteriza este pipeline existente; no establece el máximo rendimiento posible de XGBoost CUDA.',
        '', '## Observaciones: memoria y carga','',
        '| Escenario | Batch | RSS modelos (MiB) | Incremento al cargar (MiB) | Pico RSS (MiB) | Δ pico inferencia (MiB) | Pico PyTorch asignada/reservada (MiB) | GPU total pico NVML (MiB) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in memoria.loc[memoria.objetivo.eq('W00300')&memoria.batch.isin([1,117043])].sort_values(['escenario','batch']).itertuples():
        board=f'{r.gpu_total_pico/2**20:.2f}' if pd.notna(r.gpu_total_pico) else 'ND'
        lines.append(f'| {r.escenario} | {r.batch} | {r.rss_modelos_residentes/2**20:.2f} | {r.incremento_carga_rss/2**20:.2f} | {r.pico_rss/2**20:.2f} | {r.incremento_pico_rss/2**20:.2f} | {r.torch_pico_asignada/2**20:.2f}/{r.torch_pico_reservada/2**20:.2f} | {board} |')
    lines += ['', 'Se utilizaron 16 procesos independientes: uno por componente/ensemble y escenario. Cada proceso contiene solo el objetivo correspondiente, sus dependencias y la tabla de desarrollo. Los siete batches se recorren en orden creciente, con tres inferencias por batch; se libera la caché PyTorch entre batches, pero no se reinicia el allocator nativo de las otras bibliotecas. Por ello los baselines de batches sucesivos pueden incorporar cachés anteriores.',
        '', 'RAM = RSS/working set del proceso, con base después de importar bibliotecas y leer desarrollo; el incremento al cargar no equivale al tamaño en disco ni al total del proceso. Se muestrea RSS y NVML nominalmente cada 5 ms, conservando los intervalos realmente observados y las muestras. Los picos muy breves pueden no capturarse. PyTorch ofrece picos del allocator con mayor resolución, pero no contabiliza las asignaciones de XGBoost o del driver. Memoria reservada y asignada no se suman. NVML informa uso de toda la placa, incluido escritorio y otros procesos: no se atribuye al teacher. La VRAM privada total del proceso bajo WDDM no está disponible con esta instrumentación. No se suman picos individuales para estimar el ensemble: W00300 se mide directamente.',
        '', 'Los tiempos de carga constan aparte, incluyendo lectura, deserialización, preprocesadores y traslado del modelo cuando corresponde. Son cargas en procesos nuevos con posible caché del sistema operativo; no son latencias de disco frío. La carga de CUDA/bibliotecas y el arranque del intérprete no forman parte de la inferencia residente.',
        '', '## Observaciones: entrenamiento histórico','',
        '| Etapa | Suma registrada de ajuste (s) |', '|---|---:|']
    for stage,group in h.groupby('etapa'):lines.append(f'| {stage} | {group.ajuste_s.sum():.3f} |')
    lines += ['', 'CV contiene cinco folds de las siete configuraciones seleccionadas; en MLP `ajuste` ya incluye selección interna + reajuste, por lo que no se vuelven a sumar esas columnas. Local y definitivo corresponden a siete ajustes congelados cada uno, con épocas ya fijadas. Son sumas de tiempos de componentes, no tiempos CPU agregados ni un nuevo cronometraje controlado de entrenamiento. Dispositivos y fuentes originales se conservan por fila.',
        '', 'El costo de investigación se recupera parcialmente para los tres runs únicos de procedencia (screening, combinación de familias y reoptimización). Incluye candidatos descartados. Las sumas de esos runs no se añaden a las de CV seleccionada porque se solapan. No existe aquí un total fiable del costo de todas las fases históricas, ejecución humana, intentos fallidos o compilación. Se identifican como no disponibles; no se reconstruyen mediante nuevos entrenamientos.',
        '', '## Referencias predictivas y control numérico','',
        'AUC CV 0.920350647439; AUC OOF agrupado 0.920322733; AUC holdout 0.925073841319; Log Loss holdout 0.250861756509; Brier holdout 0.072034772249. Son referencias históricas de evaluaciones reutilizadas, no una nueva estimación independiente. No se vuelven a consultar etiquetas reservadas.',
        '', 'Se contrastan los adaptadores CPU/híbrido y distintos batches contra la ruta oficial de inferencia de los modelos persistidos aplicada a 8192 observaciones de desarrollo. Los deltas máximos por componente y ensemble constan en `metricas_equivalencia.csv`, con tolerancia absoluta 2e-6, sin ocultar diferencias menores. La referencia no usa OOF ni predicciones de Kaggle. Esta comprobación no mide calidad predictiva en datos nuevos.',
        '', '## Inferencias e hipótesis para la siguiente fase','']
    pivot=e.pivot(index='batch',columns='escenario',values='mediana_s')
    benefits=[int(n) for n in pivot.index if pivot.loc[n,'Hibrido']<pivot.loc[n,'CPU']]
    lines += [f'En esta ejecución el escenario híbrido reduce la mediana E2E en los batches {benefits}. Esto depende del costo fijo, tamaño de batch, ruta de XGBoost y hardware; no se extrapola automáticamente a otros despliegues.',
        '', 'La destilación podría eliminar la ejecución de varios boosters, las cuatro representaciones y/o sus transformaciones, y parte del costo de carga. No elimina necesariamente las transferencias ni todo el preprocesamiento: dependerá de las entradas y dispositivo del student. No se ha medido todavía ningún ahorro real de destilación.',
        '', 'Los futuros students deben compararse con exactamente los mismos IDs, batches, warmup, repeticiones, cuatro hilos, API de salida CPU, escenarios, sincronización y proceso de memoria. Registrar AUC/Log Loss/Brier en un protocolo predictivo independiente que se autorice después, delta respecto al teacher, tamaño, p50/p95 E2E, throughput, carga, pico RSS y VRAM con igual cobertura. Evitar una única cifra de speedup que mezcle escenarios o batches.',
        '', 'Como hipótesis de trabajo se propone investigar una reducción ≥5× del payload persistido, ≥2× de latencia E2E para batch 1 y ≥2× de throughput en batch 8192, manteniendo una pérdida de AUC ≤0.001 en el protocolo predictivo futuro. Son objetivos cuantitativos, no resultados ni garantías. Para RAM debe fijarse una meta sobre incremento atribuible al modelo, no sobre toda la infraestructura de PyTorch; para VRAM se necesita mejorar la atribución al proceso antes de fijar una meta fiable.',
        '', '## Interferencias y limitaciones','',
        'Se conservan CPU-segundos consumidos por otros procesos durante cada escenario en los archivos `interferencia_*.json`. Incluyen escritorio, servicios y el proceso padre; no se concluye ausencia de interferencia por no ver actividad. No se deshabilitan servicios ni se fija afinidad, frecuencia de CPU/GPU o modo energético. Los escenarios se ejecutan secuencialmente, CPU y luego híbrido; los casos dentro de cada escenario se aleatorizan de forma determinista. La variabilidad y posibles derivas térmicas/de caché son parte de las limitaciones de este benchmark de escritorio.',
        '', 'No se construye una frontera de Pareto sin students, no se implementa destilación y no se inicia la fase siguiente.']
    text='\n'.join(lines)+'\n'
    (PHASE/'02_conclusiones.md').write_text(text,encoding='utf-8')
    (out/'conclusiones.md').write_text(text,encoding='utf-8')
