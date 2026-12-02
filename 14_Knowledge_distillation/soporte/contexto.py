"""Fuentes congeladas y contratos de aislamiento de la fase 14; sin crear particiones."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
from fractions import Fraction
from pathlib import Path
from contextlib import contextmanager
import json
import sys
import warnings
import numpy as np
import pandas as pd
import psutil
import torch

ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'14_Knowledge_distillation'
SUB=ROOT/'99_Submissions/SUB_004'
REOPT=ROOT/'11_Reoptimizacion_de_modelos/00_resultados/REOPT_20261130_223718_022588'
SCREEN=ROOT/'10_Feature_engineering/00_resultados/FE_SCREEN_20261130_185545_376826'
DIAG=ROOT/'05_Evaluacion_errores_SUB_001/00_resultados'
sys.path.insert(0,str(ROOT/'10_Feature_engineering/soporte'))
sys.path.insert(0,str(ROOT/'08_Benchmark_MLP/soporte'))
from feature_engineering import FeatureConfig, feature_names, transform_features, ORIGINALS
from benchmark_mlp import (MLP, seed_everything, preprocess_fit, transform, epoch_fit,
                           evaluate_tensor, synchronize)

@dataclass(frozen=True)
class Protocolo:
    teacher: str = 'W00300'
    hilos: int = 4
    semilla_boosters: int = 42
    semilla_neuronal: int = 20001
    epocas_N1: int = 56
    epocas_N2: int = 55
    max_ajustes_teachers: int = 70
    precision_blending: str = 'float64'
    dispositivo_neuronal: str = 'cuda'
    esquema_neuronal: str = 'F03+F07_add_28'

COMBINACIONES={f'T{"".join(map(str,c))}':c for c in combinations(range(1,6),3)}
CORRESPONDENCIA={
    5:{1:'T234',2:'T134',3:'T124',4:'T123'},
    4:{1:'T235',2:'T135',3:'T125',5:'T123'},
    3:{1:'T245',2:'T145',4:'T125',5:'T124'},
    2:{1:'T345',3:'T145',4:'T135',5:'T134'},
    1:{2:'T345',3:'T245',4:'T235',5:'T234'},
}

def ahora():return datetime.now(timezone.utc).isoformat()
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def hash_indices(values):return sha256(np.asarray(values,dtype='<i8').tobytes()).hexdigest()
def hash_obj(obj):return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
def rel(path):return Path(path).resolve().relative_to(ROOT).as_posix()
def save(path,obj):
    """Publica JSON completo mediante reemplazo atómico en el mismo directorio."""
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8')
    temp.replace(path)
def read_csv(path,**kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message="The 'float_precision'.*")
        return pd.read_csv(path,float_precision='round_trip',**kwargs)
def snapshot_sub():
    return {rel(p):digest(p) for p in SUB.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
def check_probability(p):
    p=np.asarray(p,dtype=np.float64)
    assert p.ndim==1 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p

def contexto():
    """Solo desarrollo, asignación histórica y configuraciones; nunca modelos finales."""
    sources={}
    def checked(p,expected=None):
        h=digest(p)
        if expected is not None:assert h==expected,rel(p)
        sources[rel(p)]=h;return p
    manifest=load(checked(SUB/'manifiesto.json'))
    cfg=load(checked(SUB/'configuracion_final.json',manifest['configuration_sha256']))
    assert manifest['status']=='complete' and cfg['id']=='W00300'
    parent_path=ROOT/manifest['source_configuration']
    assert digest(parent_path)==manifest['configuration_sha256']
    parent_manifest=load(checked(parent_path.parent/'manifiesto.json',manifest['source_parent_manifest_sha256']))
    training=load(checked(SCREEN/'manifiesto_entrenamiento.json',
        parent_manifest['sources'][rel(SCREEN/'manifiesto_entrenamiento.json')]))
    for p in [ROOT/'00_data/split_80_20/split_metadata.json',DIAG/'oof_procedencia.json']:
        checked(p,training['sources'][rel(p)])
    metadata=load(ROOT/'00_data/split_80_20/split_metadata.json')
    assert metadata['roles']=={'train.csv':'training','test.csv':'local_evaluation','val.csv':'unlabeled_kaggle_test'}
    provenance=load(DIAG/'oof_procedencia.json')
    train=checked(ROOT/'00_data/split_80_20/train.csv',metadata['outputs_sha256']['train.csv'])
    assert digest(train)==provenance['train_sha256']
    data=read_csv(train)
    assert len(data)==117043 and data.ID.is_unique and data.ID.notna().all()
    assert list(data.drop(columns=['ID','RECARGA']).columns)==list(ORIGINALS)
    assert set(data.RECARGA)=={0,1} and data.index.equals(pd.RangeIndex(len(data)))
    old=read_csv(checked(DIAG/'oof_predicciones_diagnostico.csv',provenance['predictions_sha256']),
                 usecols=['ID','RECARGA','fold'])
    np.testing.assert_array_equal(data.ID,old.ID);np.testing.assert_array_equal(data.RECARGA,old.RECARGA)
    assignment=old.fold.to_numpy(dtype=np.int64);assert set(assignment)==set(range(1,6))
    # Los índices se recuperan del archivo histórico; no se llama a un splitter.
    tm=load(checked(REOPT/'manifiesto_entrenamiento.json',parent_manifest['sources'][rel(REOPT/'manifiesto_entrenamiento.json')]))
    p=checked(REOPT/'particiones.npz',tm['artifact_hashes']['particiones.npz'])
    with np.load(p,allow_pickle=False) as archive:
        for f in range(1,6):
            np.testing.assert_array_equal(archive[f'fold_{f}_validation'],np.flatnonzero(assignment==f))
            np.testing.assert_array_equal(archive[f'fold_{f}_fit'],np.flatnonzero(assignment!=f))
    assert provenance['new_max_months']==3 and provenance['mid_max_months']==12
    assert provenance['cv']=={'type':'StratifiedKFold','n_splits':5,'shuffle':True,'random_state':42}
    for p in [ROOT/'10_Feature_engineering/soporte/feature_engineering.py',ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py']:
        checked(p,parent_manifest['sources'][rel(p)])
    assert len(cfg['components'])==7 and [c['alias'] for c in cfg['components']]==['C1','C2','C3','X1','L1','N1','N2']
    for c in cfg['components']:
        assert c['features']==feature_names(FeatureConfig(tuple(c['familias']),'add'))
        assert c['peso_efectivo']==float(Fraction(c['peso_exacto']))
        if c['alias'].startswith('N'):
            frozen=c['propuesta_reajuste_posterior']
            assert frozen['semilla']==20001 and frozen['epocas_fijas']==(56 if c['alias']=='N1' else 55)
            assert c['parametros']['architectures']['MLP_S']['hidden']==[64,32]
            assert c['parametros']['batch_size']==512 and c['parametros']['inference_batch_size']==8192
    assert sum(Fraction(c['peso_exacto']) for c in cfg['components'])==1
    assert len(COMBINACIONES)==10 and set(COMBINACIONES)=={'T123','T124','T125','T134','T135','T145','T234','T235','T245','T345'}
    for outer,targets in CORRESPONDENCIA.items():
        assert set(targets)==set(range(1,6))-{outer}
        for fold,t in targets.items():assert set(COMBINACIONES[t])==set(range(1,6))-{outer,fold}
    return data,assignment,cfg,sources

def particion(data,assignment,teacher):
    folds=COMBINACIONES[teacher]
    fit=np.flatnonzero(np.isin(assignment,folds));excluded=np.flatnonzero(~np.isin(assignment,folds))
    fit_ids=set(data.ID.iloc[fit]);excluded_ids=set(data.ID.iloc[excluded])
    assert not fit_ids&excluded_ids and fit_ids|excluded_ids==set(data.ID)
    assert len(fit)+len(excluded)==len(data) and set(assignment[fit])==set(folds)
    assert np.all(np.diff(fit)>0) and np.all(np.diff(excluded)>0)
    return fit,excluded

def verificar_recibo(folder,token):
    receipt=load(folder/'resultado.json');assert receipt['context_token']==token
    for name,h in receipt['artifact_hashes'].items():assert digest(folder/name)==h,(str(folder),name)
    assert receipt['status']=='complete'
    return receipt

@contextmanager
def bloqueo(run):
    """Impide entrenamientos duplicados desde dos kernels sobre la misma ejecución."""
    path=Path(run)/'ejecucion.lock';owner={'pid':os.getpid(),'created':psutil.Process().create_time(),'started':ahora()}
    if path.exists():
        previous=load(path)
        try:active=psutil.Process(previous['pid']).create_time()==previous['created']
        except psutil.NoSuchProcess:active=False
        if active:raise RuntimeError('Otra ejecución usa esta carpeta. No lanzar un segundo kernel.')
        path.unlink()  # Solo un lock propio de un proceso ya terminado, nunca modelos.
    with path.open('x',encoding='utf-8') as f:json.dump(owner,f)
    try:yield
    finally:
        if path.exists() and load(path)==owner:path.unlink()
