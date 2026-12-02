"""Benchmark CPU acotado con temporización y memoria en procesos diferentes."""
from pathlib import Path
import sys,json,gc,subprocess,warnings
import numpy as np
import pandas as pd
import psutil
import torch
import joblib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'08_Benchmark_MLP/soporte'))
sys.path.insert(0,str(ROOT/'10_Feature_engineering/soporte'))
sys.path.insert(0,str(ROOT/'13_Benchmark_computacional/soporte'))
from benchmark_mlp import MLP,transform,evaluate_tensor
from feature_engineering import transform_features,FeatureConfig,ORIGINALS
from motor import medir,resumir,Muestreador,procesos

def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def worker(out,name,mode):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    cfg=load(out/'catalogo_benchmark.json')[name]
    raw=pd.read_csv(ROOT/'00_data/split_80_20/train.csv',usecols=['ID',*ORIGINALS],float_precision='round_trip')
    raw=raw.iloc[np.random.default_rng(130042).permutation(len(raw))].reset_index(drop=True)
    original=ROOT/'13_Benchmark_computacional/00_resultados/TEACHER_20261201_170529_036133/ids_benchmark.csv'
    if original.exists():np.testing.assert_array_equal(raw.ID,pd.read_csv(original).ID)
    base=psutil.Process().memory_info().rss
    from time import perf_counter
    start=perf_counter();state=torch.load(ROOT/cfg['model'],map_location='cpu',weights_only=True)
    model=MLP(len(state['features']),**state['architecture']);model.load_state_dict(state['state_dict']);model.eval()
    pipe=joblib.load(ROOT/cfg['preprocessor']);load_seconds=perf_counter()-start
    resident=psutil.Process().memory_info().rss
    def pipeline(n):
        x=transform_features(raw.iloc[:n],FeatureConfig(('F03','F07'),'add'))
        values=transform(pipe,x.to_numpy(dtype=np.float64))
        p,_=evaluate_tensor(model,torch.as_tensor(values));return p
    timings=[];memory=[];samples=[];before=procesos()
    for n in [1,8192,len(raw)]:
        if mode=='tiempo':
            for r in medir(lambda:pipeline(n),'CPU',30 if n==1 else 10,5):
                timings.append({'escenario':'CPU','objetivo':name,'batch':n,'etapa':'extremo_a_extremo',**r})
        else:
            gc.collect();baseline=psutil.Process().memory_info().rss
            with Muestreador(.005) as sample:
                for _ in range(3):p=pipeline(n);del p
            peak=max(r['rss_bytes'] for r in sample.datos)
            memory.append({'arquitectura':name,'batch':n,'pid':psutil.Process().pid,'rss_base':base,'rss_modelos':resident,
                'incremento_carga':resident-base,'rss_pre_inferencia':baseline,'pico_rss':peak,'incremento_pico':max(0,peak-baseline),
                'muestras':len(sample.datos),'intervalo_real_mediano_s':float(np.median(np.diff([r['ns'] for r in sample.datos])/1e9)),
                'carga_s':load_seconds})
            samples.extend({'arquitectura':name,'batch':n,**r} for r in sample.datos)
    if timings:pd.DataFrame(timings).to_csv(out/f'tiempos_{name}.csv',index=False)
    if memory:
        pd.DataFrame(memory).to_csv(out/f'memoria_{name}.csv',index=False)
        pd.DataFrame(samples).to_csv(out/f'muestras_{name}.csv',index=False)
    after=procesos();external=[]
    for pid,r in after.items():
        if pid not in ('0',str(psutil.Process().pid)) and pid in before:
            delta=r['cpu_s']-before[pid]['cpu_s']
            if delta>.1:external.append({'nombre':r['nombre'],'cpu_s':delta})
    save(out/f'control_{mode}_{name}.json',{'mode':mode,'hilos':4,'CPU':True,'pid':psutil.Process().pid,
        'carga_s':load_seconds,'batch1_warmup':5,'repeticiones_batch1':30,'repeticiones_grandes':10,
        'proceso_memoria_separado':True,'datos_semilla':130042,'sin_etiquetas':True,'interferencia':external})

def ejecutar_benchmark(run,extra=None):
    run=Path(run);out=run/'benchmark_cpu';out.mkdir(exist_ok=True)
    if extra is None:
        catalog={}
        for name in ['MLP_S','MLP_M','MLP_L']:
            model=(ROOT/'15_Optimizacion_destilacion/00_resultados/ALPHA_T_01/modelos/KD15_A075_T400' if name=='MLP_S' else run/'modelos'/name)/'s20001/F1/modelo.pt'
            catalog[name]={'model':model.relative_to(ROOT).as_posix(),
                'preprocessor':'14_Knowledge_distillation/00_resultados/KD_STUDENTS_01/preprocesamiento/F1/preprocesador.joblib',
                'representante':'Semilla 20001/fold1 predefinidos, sin selección predictiva.'}
    else:catalog=extra
    save(out/'catalogo_benchmark.json',catalog)
    for name in catalog:
        for mode in ['tiempo','memoria']:
            target=out/f'{"tiempos" if mode=="tiempo" else "memoria"}_{name}.csv'
            if target.exists():continue
            r=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(out),name,mode],capture_output=True,text=True,encoding='utf-8')
            if r.returncode:raise RuntimeError(r.stderr[-4000:])
            print('Benchmark',name,mode,'completo',flush=True)
    raw=pd.concat([pd.read_csv(out/f'tiempos_{n}.csv') for n in catalog],ignore_index=True)
    raw.to_csv(out/'metricas_mediciones.csv',index=False);summary=resumir(raw);summary.to_csv(out/'metricas_resumen.csv',index=False)
    mem=pd.concat([pd.read_csv(out/f'memoria_{n}.csv') for n in catalog],ignore_index=True);mem.to_csv(out/'metricas_memoria.csv',index=False)
    save(out/'metodologia.json',{'status':'complete','escenario':'CPU','warmup':5,'repeticiones':{'1':30,'8192':10,'117043':10},
        'incluye':'F03+F07 + imputador/escalador + tensor CPU + inferencia/sigmoid + salida float64',
        'excluye':'I/O CSV, arranque, carga de modelo y bibliotecas','threads':4,'ids_compatibles_fase13':True,
        'notas':['Modelos representativos CV, no mejores semillas.','Comparación histórica teacher en otra ejecución y actividad de fondo.',
        'Student usa solo PyTorch/sklearn; no requiere bibliotecas de árboles en este proceso.',
        'RSS muestreado a 5 ms; picos breves pueden omitirse.','No sumar picos individuales.','Allocators CPU pueden retener memoria entre batches crecientes.']})
    return summary,mem

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');warnings.filterwarnings('ignore',message="The 'float_precision'.*")
    worker(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
