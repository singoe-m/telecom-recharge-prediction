"""Adaptador de solo lectura para W00300 y recuperación de evidencia histórica."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
from fractions import Fraction
import gc
import json
import sys
import tempfile
import warnings
import joblib
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[2]
SUB=ROOT/'99_Submissions/SUB_004'
sys.path.insert(0,str(ROOT/'10_Feature_engineering/soporte'))
sys.path.insert(0,str(ROOT/'08_Benchmark_MLP/soporte'))
from feature_engineering import FeatureConfig, transform_features, ORIGINALS
from benchmark_mlp import MLP

def cargar_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def huella(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def configurar(config):
    torch.set_num_threads(config.hilos)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    np.random.seed(config.semilla)
    torch.manual_seed(config.semilla)

def snapshot():
    return {p.relative_to(ROOT).as_posix():huella(p) for p in SUB.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}

def verificar_integridad():
    m=cargar_json(SUB/'manifiesto.json');cfg=cargar_json(SUB/'configuracion_final.json')
    assert m['status']=='complete' and cfg['id']=='W00300'
    assert huella(SUB/'configuracion_final.json')==m['configuration_sha256']
    checks=[]
    # No se leen predicciones ni datos de Kaggle. Solo se abren los artefactos de inferencia.
    for c in cfg['components']:
        a=c['alias'];folder=SUB/'modelos'/a;receipt=cargar_json(folder/'resultado.json')
        assert receipt['alias']==a and receipt['scope']=='final' and receipt['training_rows']==146304
        assert receipt['features']==c['features']
        assert cargar_json(folder/'parametros_solicitados.json')==c['parametros']
        for name,h in receipt['artifact_hashes'].items():
            assert huella(folder/name)==h,(a,name)
            rel=(folder/name).relative_to(ROOT).as_posix()
            if rel in m['artifacts']:assert m['artifacts'][rel]==h
            checks.append({'componente':a,'archivo':rel,'sha256':h})
        assert float(Fraction(c['peso_exacto']))==c['peso_efectivo']
        if a in ['N1','N2']:
            assert receipt['epocas']==(56 if a=='N1' else 55) and receipt['semilla']==20001
    assert sum(Fraction(c['peso_exacto']) for c in cfg['components'])==1
    return cfg,checks

def leer_desarrollo(config):
    meta=cargar_json(ROOT/'00_data/split_80_20/split_metadata.json')
    assert meta['roles']['train.csv']=='training'
    p=ROOT/'00_data/split_80_20/train.csv'
    assert huella(p)==meta['outputs_sha256']['train.csv']
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message="The 'float_precision'.*")
        # No se carga RECARGA: no es necesaria para medir cómputo.
        datos=pd.read_csv(p,usecols=['ID',*ORIGINALS],float_precision='round_trip')
    assert len(datos)==117043 and datos.ID.is_unique
    orden=np.random.default_rng(config.semilla).permutation(len(datos))
    return datos.iloc[orden].reset_index(drop=True)

class Teacher:
    """Interfaz por etapas: features → preparación → transferencia → API → salida → mezcla."""
    def __init__(self, escenario, objetivo='W00300', config=None, registros_carga=None):
        from motor import Configuracion
        self.config=config or Configuracion();self.escenario=escenario
        self.device=torch.device('cuda' if escenario=='Hibrido' else 'cpu')
        if escenario=='Hibrido':assert torch.cuda.is_available()
        cfg=cargar_json(SUB/'configuracion_final.json')
        self.componentes={c['alias']:c for c in cfg['components'] if objetivo=='W00300' or c['alias']==objetivo}
        self.aliases=list(self.componentes);self.modelos={};self.preprocesadores={};self.grupos={}
        self.carga=registros_carga if registros_carga is not None else []
        for a,c in self.componentes.items():
            f=SUB/'modelos'/a;inicio=perf_counter_ns()
            if a.startswith('N'):
                state=torch.load(f/'modelo.pt',map_location='cpu',weights_only=True)
                assert state['features']==c['features'] and state['seed']==20001
                model=MLP(len(c['features']),**state['architecture'])
                model.load_state_dict(state['state_dict']);model.to(self.device);model.eval()
                pipeline=joblib.load(f/'preprocesador.joblib')
                # Se comparte solo cuando el artefacto completo es idéntico, no por su nombre.
                group=huella(f/'preprocesador.joblib')
                self.grupos[a]=group
                self.preprocesadores.setdefault(group,pipeline)
            else:
                model=joblib.load(f/'modelo.joblib')
                names=model.feature_names_ if a.startswith('C') else model.feature_names_in_
                assert list(names)==c['features'] and list(model.classes_)==[0,1]
                if a=='X1':model.set_params(device='cuda' if escenario=='Hibrido' else 'cpu',n_jobs=self.config.hilos)
            self.modelos[a]=model
            if escenario=='Hibrido':torch.cuda.synchronize()
            self.carga.append(dict(componente=a,escenario=escenario,segundos=(perf_counter_ns()-inicio)/1e9))

    def activos(self, objetivo):
        return self.aliases if objetivo=='W00300' else [objetivo]

    def features(self,raw,objetivo):
        keys=list(dict.fromkeys(tuple(self.componentes[a]['familias']) for a in self.activos(objetivo)))
        resultado={k:transform_features(raw,FeatureConfig(k,'add')) for k in keys}
        for a in self.activos(objetivo):assert list(resultado[tuple(self.componentes[a]['familias'])].columns)==self.componentes[a]['features']
        return resultado

    def preprocesar(self,features,objetivo):
        resultado={}
        for a in self.activos(objetivo):
            if a.startswith('N'):
                g=self.grupos[a]
                if g not in resultado:
                    x=features[tuple(self.componentes[a]['familias'])].to_numpy(dtype=np.float64)
                    resultado[g]=self.preprocesadores[g].transform(x).astype(np.float32)
        return resultado

    def transferir(self,preparados):
        return {k:torch.as_tensor(x,device=self.device) for k,x in preparados.items()}

    @torch.no_grad()
    def inferir(self,features,tensores,objetivo):
        resultado={}
        for a in self.activos(objetivo):
            model=self.modelos[a]
            if a.startswith('N'):
                x=tensores[self.grupos[a]]
                logits=torch.cat([model(x[i:i+8192]) for i in range(0,len(x),8192)])
                resultado[a]=torch.sigmoid(logits)
            else:
                x=features[tuple(self.componentes[a]['familias'])]
                if a.startswith('C'):p=model.predict_proba(x,thread_count=self.config.hilos,task_type='CPU')[:,1]
                elif a=='L1':p=model.predict_proba(x,num_threads=self.config.hilos)[:,1]
                else:p=model.predict_proba(x)[:,1]
                resultado[a]=p
        return resultado

    def salida_host(self,predicciones):
        return {a:(p.cpu().numpy().astype(np.float64) if torch.is_tensor(p) else np.asarray(p,dtype=np.float64))
                for a,p in predicciones.items()}

    def combinar(self,p,objetivo):
        if objetivo!='W00300':return p[objetivo]
        y=(p['C1']+p['C2']+p['C3'])/8
        return y+p['X1']/5+p['L1']/5+9*(p['N1']+p['N2'])/80

    def pipeline(self,raw,objetivo='W00300'):
        f=self.features(raw,objetivo);p=self.preprocesar(f,objetivo);t=self.transferir(p)
        return self.combinar(self.salida_host(self.inferir(f,t,objetivo)),objetivo)

    def operaciones(self,raw,objetivo):
        """Etapas condicionadas a entradas preparadas; el E2E se mide aparte desde raw."""
        f=self.features(raw,objetivo);p=self.preprocesar(f,objetivo);t=self.transferir(p)
        q=self.inferir(f,t,objetivo);h=self.salida_host(q)
        ops={'caracteristicas':lambda:self.features(raw,objetivo)}
        if p:
            ops['preprocesamiento']=lambda:self.preprocesar(f,objetivo)
            ops['entrada_tensor_H2D' if self.escenario=='Hibrido' else 'entrada_tensor_CPU']=lambda:self.transferir(p)
        ops['inferencia_API_inclusiva']=lambda:self.inferir(f,t,objetivo)
        ops['salida_host_D2H' if self.escenario=='Hibrido' and p else 'salida_host_CPU']=lambda:self.salida_host(q)
        if objetivo=='W00300':ops['combinacion']=lambda:self.combinar(h,objetivo)
        ops['extremo_a_extremo']=lambda:self.pipeline(raw,objetivo)
        return ops

def verificar_predicciones(datos,config):
    """Referencia independiente: API oficial persistida aplicada SOLO a desarrollo."""
    sys.path.insert(0,str(ROOT/'11_Reoptimizacion_de_modelos/soporte'))
    from reoptimizacion import neural_runtime
    cfg=cargar_json(SUB/'configuracion_final.json');raw=datos.iloc[:8192];refs={}
    for c in cfg['components']:
        a=c['alias'];f=SUB/'modelos'/a;x=transform_features(raw,FeatureConfig(tuple(c['familias']),'add'))
        if a.startswith('N'):
            refs[a]=neural_runtime(c['parametros']).predict_saved(f,x,device=torch.device('cuda'))
        else:refs[a]=joblib.load(f/'modelo.joblib').predict_proba(x)[:,1].astype(np.float64)
    checks=[]
    # El particionado de GEMM puede alterar los últimos bits de float32. Se registra, no se oculta.
    for escenario in config.escenarios:
        teacher=Teacher(escenario,config=config)
        for n in [1,32,128,512,1024,8192]:
            f=teacher.features(raw.iloc[:n],'W00300');p=teacher.preprocesar(f,'W00300')
            computed=teacher.salida_host(teacher.inferir(f,teacher.transferir(p),'W00300'))
            for a in teacher.aliases:
                delta=float(np.max(np.abs(computed[a]-refs[a][:n])))
                assert delta<=2e-6,(escenario,n,a,delta)
                checks.append(dict(escenario=escenario,batch=n,componente=a,max_diferencia=delta,tolerancia=2e-6))
            reference=teacher.combinar({a:v[:n] for a,v in refs.items()},'W00300')
            delta=float(np.max(np.abs(teacher.combinar(computed,'W00300')-reference)))
            assert delta<=2e-6
            checks.append(dict(escenario=escenario,batch=n,componente='W00300',max_diferencia=delta,tolerancia=2e-6))
        del teacher;gc.collect();torch.cuda.empty_cache()
    return pd.DataFrame(checks)

def estructura():
    filas=[];cfg=cargar_json(SUB/'configuracion_final.json')
    for c in cfg['components']:
        a=c['alias'];folder=SUB/'modelos'/a;depths=[];nodes=0;leaves=0;params=None
        pre=folder/'preprocesador.joblib'
        if a.startswith('N'):
            path=folder/'modelo.pt';state=torch.load(path,map_location='cpu',weights_only=True)
            params=sum(v.numel() for v in state['state_dict'].values());ntrees=None
        else:
            path=folder/'modelo.joblib';model=joblib.load(path)
            if a.startswith('C'):
                with tempfile.TemporaryDirectory() as tmp:
                    out=Path(tmp)/'estructura.json';model.save_model(str(out),format='json')
                    trees=cargar_json(out)['oblivious_trees']
                for tree in trees:
                    d=len(tree.get('splits') or []);l=len(tree['leaf_values'])
                    assert l==2**d
                    depths.append(d);leaves+=l;nodes+=2*l-1
            else:
                trees=([json.loads(t) for t in model.get_booster().get_dump(dump_format='json')] if a=='X1'
                       else [t['tree_structure'] for t in model.booster_.dump_model()['tree_info']])
                def walk(t,d=0):
                    if 'children' in t:children=t['children']
                    elif 'left_child' in t:children=[t['left_child'],t['right_child']]
                    else:return (1,1,d)
                    stats=[walk(k,d+1) for k in children]
                    return 1+sum(v[0] for v in stats),sum(v[1] for v in stats),max(v[2] for v in stats)
                for t in trees:
                    n,l,d=walk(t);nodes+=n;leaves+=l;depths.append(d)
            ntrees=len(trees);del model
        filas.append(dict(componente=a,modelo=c['modelo'],n_features=len(c['features']),arboles=ntrees,
            profundidad_min=min(depths) if depths else None,profundidad_max=max(depths) if depths else None,
            profundidad_media=float(np.mean(depths)) if depths else None,nodos=nodes if depths else None,
            hojas=leaves if depths else None,parametros_neuronales=params,
            modelo_bytes=path.stat().st_size,preprocesador_bytes=pre.stat().st_size if pre.exists() else 0,
            peso_exacto=c['peso_exacto']))
    return pd.DataFrame(filas)

def historia():
    cfg=cargar_json(SUB/'configuracion_final.json');manifest=cargar_json(SUB/'manifiesto.json')
    rows=[];fuentes={}
    for c in cfg['components']:
        alias=c['alias'];source=ROOT/c['source_run'];p=source/'metricas_entrenamiento.csv'
        m=cargar_json(source/'manifiesto_entrenamiento.json')
        analisis=cargar_json(source/'manifiesto_analisis.json')
        assert huella(p)==analisis['artifact_hashes']['metricas_entrenamiento.csv']
        d=pd.read_csv(p);filtered=d.loc[d.id.eq(c['source_column'])];assert len(filtered)==5
        fuentes[c['source_run']]=(d,m)
        for _,r in filtered.iterrows():
            rows.append(dict(componente=alias,etapa='CV_configuracion_elegida',fold=int(r.fold),
                ajuste_s=float(r.segundos_ajuste),seleccion_interna_s=r.get('segundos_seleccion',np.nan),
                reajuste_s=r.get('segundos_reajuste',np.nan),total_registrado_s=float(r.segundos_totales),
                dispositivo=r.dispositivo,fuente=p.relative_to(ROOT).as_posix()))
        for scope,folder in [('local',ROOT/manifest['evaluation_run']/'modelos'/alias),('definitivo',SUB/'modelos'/alias)]:
            receipt=cargar_json(folder/'resultado.json')
            rows.append(dict(componente=alias,etapa=scope,fold=None,ajuste_s=receipt['fit_seconds'],
                seleccion_interna_s=0,reajuste_s=receipt['fit_seconds'],total_registrado_s=None,
                dispositivo=receipt['device'],fuente=(folder/'resultado.json').relative_to(ROOT).as_posix()))
    research=[]
    for folder,(df,m) in fuentes.items():
        research.append(dict(fuente=folder,configuraciones=df.id.nunique(),filas_folds=len(df),
            suma_ajustes_registrados_s=float(df.segundos_ajuste.sum()),
            suma_totales_registrados_s=float(df.segundos_totales.sum()),
            invocacion_registrada_s=m.get('invocation_seconds',m.get('last_invocation_seconds'))))
    return pd.DataFrame(rows),pd.DataFrame(research)
