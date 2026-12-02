"""Medición genérica de pipelines residentes, sin entrenamiento ni métricas predictivas."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter_ns, sleep
from datetime import datetime, timezone
import ctypes
import gc
import json
import platform
import subprocess
import sys
import threading
import warnings
import numpy as np
import pandas as pd
import psutil
import torch

@dataclass(frozen=True)
class Configuracion:
    batches: tuple = (1, 32, 128, 512, 1024, 8192, 'completo')
    escenarios: tuple = ('CPU', 'Hibrido')
    warmup: int = 5
    repeticiones: int = 30
    repeticiones_grandes: int = 10
    umbral_grande: int = 8192
    hilos: int = 4
    semilla: int = 130042
    muestreo_memoria_s: float = .005
    adaptador_modulo: str = 'teacher'
    adaptador_clase: str = 'Teacher'

    def repeticiones_para(self, n):
        return self.repeticiones_grandes if n >= self.umbral_grande else self.repeticiones

def guardar(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str)+'\n', encoding='utf-8')

def sincronizar(escenario):
    if escenario == 'Hibrido':
        torch.cuda.synchronize()

def implementar(config):
    """Un futuro student puede aportar su adaptador y fuente sin cambiar los relojes."""
    from importlib import import_module
    modulo=import_module(config.adaptador_modulo)
    return getattr(modulo,config.adaptador_clase),modulo.leer_desarrollo,modulo.configurar

def medir(operacion, escenario, repeticiones, warmup=5):
    """Tiempo de pared síncrono. Retiene la salida hasta después de leer el reloj."""
    for _ in range(warmup):
        salida = operacion()
        sincronizar(escenario)
        del salida
    tiempos = []
    for repeticion in range(repeticiones):
        sincronizar(escenario)
        inicio = perf_counter_ns()
        salida = operacion()
        sincronizar(escenario)
        tiempos.append({'repeticion': repeticion+1, 'segundos': (perf_counter_ns()-inicio)/1e9})
        del salida
    return tiempos

def resumir(datos):
    filas = []
    for claves, grupo in datos.groupby(['escenario','objetivo','batch','etapa'], sort=False):
        t = grupo.segundos.to_numpy()
        escenario, objetivo, batch, etapa = claves
        media = float(t.mean()); mediana = float(np.median(t))
        filas.append(dict(escenario=escenario, objetivo=objetivo, batch=int(batch), etapa=etapa,
            repeticiones=len(t), media_s=media, mediana_s=mediana, desviacion_s=float(t.std(ddof=1)),
            p05_s=float(np.quantile(t,.05)), p50_s=mediana, p95_s=float(np.quantile(t,.95)),
            p99_s=float(np.quantile(t,.99)), observaciones_s=int(batch)/mediana,
            segundos_observacion=mediana/int(batch), throughput_media=int(batch)/media))
    return pd.DataFrame(filas)

def procesos():
    salida = {}
    for p in psutil.process_iter(['pid','name','cpu_times','memory_info']):
        try:
            i=p.info; t=i['cpu_times']
            salida[str(i['pid'])]={'nombre':i['name'],'cpu_s':t.user+t.system,'rss':i['memory_info'].rss}
        except (psutil.Error, TypeError):
            pass
    return salida

def entorno():
    from importlib.metadata import version
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
        cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version,memory.used,utilization.gpu',
                        '--format=csv,noheader'], capture_output=True, text=True, check=True).stdout.strip()
    return dict(fecha_utc=datetime.now(timezone.utc).isoformat(), cpu=cpu, gpu_nvidia_smi=gpu,
        ram_bytes=psutil.virtual_memory().total, ram_disponible_bytes=psutil.virtual_memory().available,
        cpu_logicos=psutil.cpu_count(), cpu_fisicos=psutil.cpu_count(logical=False),
        so=platform.platform(), python=sys.version, ejecutable=sys.executable,
        versiones={k:version(k) for k in ['numpy','pandas','scikit-learn','torch','xgboost','catboost',
                                             'lightgbm','joblib','psutil','matplotlib','nbclient']},
        precision={'features':'float64; originales conservan dtype', 'MLP':'float32, sin AMP/TF32',
                   'probabilidades_blending':'float64'},
        reloj=vars(__import__('time').get_clock_info('perf_counter')))

class MemoriaGPU:
    """NVML del driver existente: memoria usada de TODA la GPU, no atribuible al proceso."""
    def __init__(self):
        self.lib=None
        try:
            lib=ctypes.WinDLL('nvml.dll')
            assert lib.nvmlInit_v2()==0
            handle=ctypes.c_void_p()
            assert lib.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(handle))==0
            self.lib=lib; self.handle=handle
        except (OSError, AssertionError, AttributeError):
            pass

    def usada(self):
        if self.lib is None:return None
        class Info(ctypes.Structure):
            _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
        info=Info()
        if self.lib.nvmlDeviceGetMemoryInfo(self.handle,ctypes.byref(info))!=0:return None
        return int(info.used)

class Muestreador:
    def __init__(self, intervalo):
        self.intervalo=intervalo;self.proc=psutil.Process();self.gpu=MemoriaGPU()
        self.datos=[];self.stop=threading.Event()
    def tomar(self):
        self.datos.append({'ns':perf_counter_ns(),'rss_bytes':self.proc.memory_info().rss,
                           'gpu_total_usada_bytes':self.gpu.usada()})
    def ciclo(self):
        while not self.stop.wait(self.intervalo):self.tomar()
    def __enter__(self):
        self.tomar();self.thread=threading.Thread(target=self.ciclo,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();self.tomar()

def trabajador_tiempos(salida, escenario, config):
    Teacher,leer_desarrollo,configurar=implementar(config)
    configurar(config); datos=leer_desarrollo(config)
    inicio_procesos=procesos();carga=[]
    teacher=Teacher(escenario, config=config, registros_carga=carga)
    pd.DataFrame(carga).to_csv(salida/f'carga_{escenario}.csv',index=False)
    casos=[(o,len(datos) if b=='completo' else b) for o in [*teacher.aliases,'W00300'] for b in config.batches]
    np.random.default_rng(config.semilla).shuffle(casos)
    filas=[];checks=[]
    for posicion,(objetivo,n) in enumerate(casos,1):
        raw=datos.iloc[:n]; operaciones=teacher.operaciones(raw,objetivo)
        referencia=operaciones['extremo_a_extremo']()
        assert referencia.shape==(n,) and np.isfinite(referencia).all()
        for etapa,op in operaciones.items():
            tiempos=medir(op,escenario,config.repeticiones_para(n),config.warmup)
            filas.extend(dict(escenario=escenario,objetivo=objetivo,batch=n,etapa=etapa,**t) for t in tiempos)
        np.testing.assert_allclose(operaciones['extremo_a_extremo'](), referencia, rtol=0, atol=0)
        checks.append(dict(objetivo=objetivo,batch=n,repeticion_identica=True))
        del operaciones;gc.collect()
        if posicion%8==0:print(escenario, posicion,'/',len(casos),'casos temporales',flush=True)
        # Permite recuperar el trabajo completado si ocurre una interrupción.
        pd.DataFrame(filas).to_csv(salida/f'mediciones_{escenario}.csv',index=False)
    fin_procesos=procesos();deltas=[]
    for pid,p in fin_procesos.items():
        if pid in inicio_procesos and int(pid)!=os.getpid():
            delta=p['cpu_s']-inicio_procesos[pid]['cpu_s']
            if delta>.1:deltas.append(dict(pid=pid,nombre=p['nombre'],cpu_s=delta,rss_bytes=p['rss']))
    guardar(salida/f'interferencia_{escenario}.json',sorted(deltas,key=lambda r:r['cpu_s'],reverse=True)[:15])
    guardar(salida/f'controles_tiempos_{escenario}.json',checks)

def trabajador_memoria(salida, escenario, objetivo, config):
    Teacher,leer_desarrollo,configurar=implementar(config)
    configurar(config);datos=leer_desarrollo(config)
    antes_contexto=psutil.Process().memory_info().rss
    if escenario=='Hibrido':torch.cuda.init();sincronizar(escenario)
    base=psutil.Process().memory_info().rss
    carga=[]
    with Muestreador(config.muestreo_memoria_s) as muestra_carga:
        teacher=Teacher(escenario, objetivo, config, carga)
        sincronizar(escenario)
    residente=psutil.Process().memory_info().rss
    filas=[];muestras=[]
    for b in config.batches:
        n=len(datos) if b=='completo' else b
        gc.collect()
        if escenario=='Hibrido':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        baseline=psutil.Process().memory_info().rss
        gpu_base=MemoriaGPU().usada()
        with Muestreador(config.muestreo_memoria_s) as muestra:
            for _ in range(3):
                p=teacher.pipeline(datos.iloc[:n],objetivo);sincronizar(escenario);del p
        rss_peak=max(r['rss_bytes'] for r in muestra.datos)
        used=[r['gpu_total_usada_bytes'] for r in muestra.datos if r['gpu_total_usada_bytes'] is not None]
        intervalos=np.diff([r['ns'] for r in muestra.datos])/1e9
        filas.append(dict(escenario=escenario,objetivo=objetivo,batch=n,pid=os.getpid(),
            rss_antes_contexto=antes_contexto,rss_base_librerias_datos=base,rss_modelos_residentes=residente,
            incremento_carga_rss=residente-base,pico_carga_rss=max(r['rss_bytes'] for r in muestra_carga.datos),
            rss_antes_inferencia=baseline,pico_rss=rss_peak,incremento_pico_rss=max(0,rss_peak-baseline),
            gpu_total_base=gpu_base,gpu_total_pico=max(used) if used else None,
            torch_asignada=torch.cuda.memory_allocated() if escenario=='Hibrido' else 0,
            torch_reservada=torch.cuda.memory_reserved() if escenario=='Hibrido' else 0,
            torch_pico_asignada=torch.cuda.max_memory_allocated() if escenario=='Hibrido' else 0,
            torch_pico_reservada=torch.cuda.max_memory_reserved() if escenario=='Hibrido' else 0,
            muestras=len(muestra.datos),intervalo_real_mediano_s=float(np.median(intervalos)),
            intervalo_real_max_s=float(max(intervalos))))
        muestras.extend(dict(escenario=escenario,objetivo=objetivo,batch=n,**r) for r in muestra.datos)
    pd.DataFrame(filas).to_csv(salida/f'memoria_{escenario}_{objetivo}.csv',index=False)
    pd.DataFrame(muestras).to_csv(salida/f'muestras_memoria_{escenario}_{objetivo}.csv',index=False)
    guardar(salida/f'carga_memoria_{escenario}_{objetivo}.json',carga)

def subproceso(modo, salida, escenario, objetivo='W00300'):
    args=[sys.executable,str(Path(__file__).resolve()),modo,str(salida),escenario,objetivo]
    # Se usan pipes: no se abre una ventana interactiva en Windows.
    resultado=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')
    (salida/f'operacion_{modo}_{escenario}_{objetivo}.log').write_text(resultado.stdout+resultado.stderr,encoding='utf-8')
    if resultado.returncode:
        raise RuntimeError(resultado.stderr[-6000:]+'\n'+resultado.stdout[-1000:])
    if resultado.stdout:print(resultado.stdout,flush=True)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');warnings.filterwarnings('ignore',message="The 'float_precision'.*")
    modo,folder,escenario,objetivo=sys.argv[1:]
    config=Configuracion(**json.loads((Path(folder)/'configuracion.json').read_text(encoding='utf-8')))
    with warnings.catch_warnings(record=True) as avisos:
        if modo=='tiempos':trabajador_tiempos(Path(folder),escenario,config)
        else:trabajador_memoria(Path(folder),escenario,objetivo,config)
    guardar(Path(folder)/f'avisos_{modo}_{escenario}_{objetivo}.json',
        sorted(set(str(a.message) for a in avisos)))
