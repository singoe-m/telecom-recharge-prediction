"""Última exploración: dos anchos nuevos, soft targets congelados y 30 ajustes."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from copy import deepcopy
from time import perf_counter
import ast,json,gc,sys,warnings
import numpy as np
import pandas as pd
import joblib
import torch
from torch import nn
from scipy.special import expit

ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'16_Capacidad_neuronal'
R14=ROOT/'14_Knowledge_distillation/00_resultados/KD_STUDENTS_01'
RT=ROOT/'14_Knowledge_distillation/00_resultados/KD_TEACHERS_01'
R15=ROOT/'15_Optimizacion_destilacion/00_resultados/ALPHA_T_01'
S_ID='KD15_A075_T400'
sys.path.insert(0,str(ROOT/'14_Knowledge_distillation/soporte'))
from contexto import (contexto,MLP,FeatureConfig,transform_features,transform,seed_everything,
    evaluate_tensor,synchronize,load,save,digest,hash_obj,hash_indices,rel,ahora,read_csv,
    check_probability,particion,CORRESPONDENCIA,bloqueo,verificar_recibo)
from students import hash_tensor,hash_modelo
from evaluacion_students import metricas,fidelidad,mascaras
from teachers_internos import hardware

ARQUITECTURAS={'MLP_S':[64,32],'MLP_M':[128,64],'MLP_L':[256,128]}
PARAMETROS_ESPERADOS={'MLP_S':3969,'MLP_M':12033,'MLP_L':40449}
SEMILLAS=(20001,20002,20003)
DEVICE=torch.device('cuda')
SUB4=ROOT/'99_Submissions/SUB_004'
ACADEMICO=SUB4/'Solucion_final.ipynb'

def snapshot4():
    # La única edición autorizada dentro de SUB_004 es la extensión del notebook.
    return {rel(p):digest(p) for p in SUB4.rglob('*') if p.is_file() and p!=ACADEMICO and '__pycache__' not in p.parts}

def runtime15():
    """Recupera tres funciones puras del notebook aprobado sin ejecutar sus celdas."""
    path=ROOT/'15_Optimizacion_destilacion/notebooks/01_alpha_temperatura.ipynb'
    nb=load(path);names={'probabilidad_temperada','perdida15','diagnosticos'};nodes=[]
    assert hash_obj([''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'])==load(R15/'plan_congelado.json')['codigo_notebook_sha256']
    for c in nb['cells']:
        if c['cell_type']=='code':
            nodes += [n for n in ast.parse(''.join(c['source'])).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==names
    import students as kd14
    ns={'np':np,'torch':torch,'nn':nn,'expit':expit,'EPS_LOGIT':np.finfo(np.float64).eps,
        'check_probability':check_probability,'kd14':kd14}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
    return ns

def leer():
    """Solo desarrollo; no depende de la huella del notebook académico que se ampliará."""
    data,fold,cfg,sources=contexto();m=load(RT/'manifiesto.json')
    assert m['status']=='complete' and m['auditoria']['estado']=='PASS'
    target_manifest=RT/'datasets_destilacion/manifiesto.json'
    assert digest(target_manifest)==m['datasets_manifest_sha256']
    targets={}
    for r in load(target_manifest)['contextos']:
        f=r['outer_fold'];p=ROOT/r['dataset'];assert digest(p)==r['sha256']
        d=read_csv(p);fit=np.flatnonzero(fold!=f);valid=np.flatnonzero(fold==f)
        np.testing.assert_array_equal(d.row_index,fit);np.testing.assert_array_equal(d.ID,data.ID.iloc[fit])
        np.testing.assert_array_equal(d.RECARGA,data.RECARGA.iloc[fit]);assert d.outer_fold.eq(f).all()
        for k,t in CORRESPONDENCIA[f].items():
            train,_=particion(data,fold,t)
            assert set(data.ID.iloc[train]).isdisjoint(set(d.loc[d.fold.eq(k),'ID'])|set(data.ID.iloc[valid]))
        check_probability(d.p_teacher);targets[f]=d;sources[rel(p)]=digest(p)
    state=load(R15/'estado.json');assert state['status']=='complete' and state['ajustes_nuevos']==150
    for name in ['metricas_resumen.csv','metricas_por_semilla.csv','metricas_por_fold.csv']:
        p=R15/name;assert digest(p)==state['artifact_hashes'][name];sources[rel(p)]=digest(p)
    summary=read_csv(R15/'metricas_resumen.csv');selected=summary.set_index('configuracion').loc[S_ID]
    assert selected.alpha==.75 and selected['T']==4.
    assert np.isclose(selected.auc_cv_media_semillas,.919265786355,atol=1e-12,rtol=0)
    return data,fold,cfg,targets,sources

def preparar():
    data,fold,cfg,targets,sources=leer();env=hardware()
    assert env['versiones']==load(R14/'entorno.json')['versiones']
    code={rel(PHASE/'soporte'/name):digest(PHASE/'soporte'/name) for name in ['capacidad.py','analisis_capacidad.py','benchmark.py']}
    frozen={'sources':sources,'source_hashes':code,'architectures':ARQUITECTURAS,
        'parameters':next(c['parametros'] for c in cfg['components'] if c['alias']=='N1'),
        'alpha':.75,'T':4.,'epochs':56,'seeds':SEMILLAS,'budget':30,'versions':env['versiones'],
        'orders_policy':'Replay exacto MLP_S fase15; compartidos entre anchos. RNG Dropout distinto por dimensión.',
        'tiny_auc_delta':.00005,'selection_rule':'Máximo AUC; si Δ<=0.00005 y mayor gana <12/15 pares, menor ancho.'}
    token=hash_obj(frozen);run=PHASE/'00_resultados/CAPACIDAD_01'
    if run.exists():assert load(run/'plan.json')['context_token']==token
    else:
        run.mkdir(parents=True);save(run/'plan.json',{'context_token':token,'created_utc':ahora(),**frozen})
        save(run/'registro.json',{});save(run/'SUB004_protegido.json',snapshot4());save(run/'entorno.json',env)
    return run

def cargar_fold(data,fold,targets,f):
    fit=np.flatnonzero(fold!=f);valid=np.flatnonzero(fold==f)
    p=R14/f'preprocesamiento/F{f}/preprocesador.joblib';receipt=load(p.parent/'resultado.json')
    assert digest(p)==receipt['artifact_hashes'][p.name] and receipt['fit_indices_sha256']==hash_indices(fit)
    assert receipt['fit_ids_sha256']==hash_indices(data.ID.iloc[fit])
    x=transform_features(data,FeatureConfig(('F03','F07'),'add'));pipe=joblib.load(p)
    assert int(pipe[-1].n_samples_seen_)==len(fit)
    return {'fit':fit,'valid':valid,'xf':transform(pipe,x.iloc[fit].to_numpy(dtype=np.float64)),
        'xv':transform(pipe,x.iloc[valid].to_numpy(dtype=np.float64)),'y':data.RECARGA.iloc[fit].to_numpy(),
        'p1':targets[f].p_teacher.to_numpy(),'features':list(x.columns),'pre':p,'pre_sha':digest(p)}

def recuperar_ordenes(run,cache,f,seed):
    """Reproduce solo randperm/Dropout de S; no entrena ni usa pesos aprendidos."""
    folder=run/'ordenes'/f's{seed}_F{f}';folder.mkdir(parents=True,exist_ok=True)
    p=R15/'modelos'/S_ID/f's{seed}'/f'F{f}'/'control_pareado.json'
    receipt=load(p.parent/'resultado.json');assert digest(p)==receipt['artifact_hashes'][p.name]
    reference=load(p);token=hash_obj({'source':digest(p),'fit':hash_indices(cache['fit'])})
    if (folder/'resultado.json').exists():
        verificar_recibo(folder,token)
        with np.load(folder/'ordenes.npz',allow_pickle=False) as z:return z['orders']
    seed_everything(seed);dummy=MLP(28,[64,32],.2).to(DEVICE)
    assert hash_modelo(dummy)==reference['inicializacion_sha256'];del dummy
    assert {'cpu':hash_tensor(torch.get_rng_state()),'cuda':hash_tensor(torch.cuda.get_rng_state())}==reference['rng_inicial']
    orders=[];n=len(cache['fit'])
    for epoch in range(56):
        r=reference['traza_epocas'][epoch]
        assert hash_tensor(torch.get_rng_state())==r['rng_start']['cpu']
        assert hash_tensor(torch.cuda.get_rng_state())==r['rng_start']['cuda']
        order=torch.randperm(n,device=DEVICE);assert hash_tensor(order)==r['order_sha256']
        orders.append(order.cpu().numpy())
        for start in range(0,n,512):
            nn.functional.dropout(torch.ones((min(512,n-start),64),device=DEVICE),p=.2,training=True)
        assert hash_tensor(torch.cuda.get_rng_state())==r['rng_end']['cuda']
    orders=np.stack(orders);np.savez_compressed(folder/'ordenes.npz',orders=orders)
    save(folder/'resultado.json',{'status':'complete','context_token':token,'replay_no_training':True,
        'artifact_hashes':{'ordenes.npz':digest(folder/'ordenes.npz')}})
    return orders

def ajustar(run,name,f,seed,cache,orders,runtime):
    folder=run/'modelos'/name/f's{seed}'/f'F{f}';key=f'{name}/s{seed}/F{f}'
    plan=load(run/'plan.json');token=hash_obj({'context':plan['context_token'],'case':key,'fit':hash_indices(cache['fit']),'pre':cache['pre_sha']})
    registry=load(run/'registro.json')
    if (folder/'resultado.json').exists():
        r=verificar_recibo(folder,token)
        assert key in registry
        registry[key].update(status='complete',sha256=digest(folder/'resultado.json'));save(run/'registro.json',registry)
        return r
    if key in registry:raise RuntimeError(f'{key} incompleto: no duplicar ajuste.')
    assert len(registry)<30
    folder.mkdir(parents=True,exist_ok=True);registry[key]={'status':'iniciado','token':token};save(run/'registro.json',registry)
    seed_everything(seed);model=MLP(28,ARQUITECTURAS[name],.2).to(DEVICE)
    assert sum(p.numel() for p in model.parameters())==PARAMETROS_ESPERADOS[name]
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    initial=hash_modelo(model)
    xt=torch.as_tensor(cache['xf'],device=DEVICE);yr=torch.as_tensor(cache['y'],dtype=torch.float32,device=DEVICE)
    pt=torch.as_tensor(cache['p1'],dtype=torch.float32,device=DEVICE)
    q,_=runtime['probabilidad_temperada'](cache['p1'],4.)
    qt=torch.as_tensor(q,dtype=torch.float32,device=DEVICE)
    history=[];start=perf_counter()
    for epoch in range(56):
        begin=perf_counter();model.train();order=torch.as_tensor(orders[epoch],device=DEVICE)
        accumulated=torch.zeros((),device=DEVICE)
        for begin_batch in range(0,len(xt),512):
            ix=order[begin_batch:begin_batch+512];opt.zero_grad(set_to_none=True)
            loss=runtime['perdida15'](model(xt[ix]),yr[ix],qt[ix],.75,4.)
            loss.backward();opt.step();accumulated+=loss.detach()*len(ix)
        value=float((accumulated/len(xt)).item());synchronize(DEVICE)
        if not np.isfinite(value):raise FloatingPointError('Pérdida no finita; no cambiar configuración.')
        training_s=perf_counter()-begin;begin=perf_counter()
        hard,soft,eff,_=runtime['diagnosticos'](model,xt,yr,pt,qt,.75,4.);synchronize(DEVICE)
        history.append({'arquitectura':name,'fold':f,'semilla':seed,'epoca':epoch+1,
            'loss_online':value,'BCE_real_T1':hard,'BCE_teacher_T1':soft,'loss_efectiva_eval':eff,
            'segundos_ajuste':training_s,'segundos_diagnostico':perf_counter()-begin,
            'order_sha256':hash_tensor(order)})
    seconds=perf_counter()-start
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
        'architecture':{'hidden':ARQUITECTURAS[name],'dropout':.2},'features':cache['features'],
        'epoch':56,'seed':seed,'alpha':.75,'T_loss':4.,'inference_T':1.},folder/'modelo.pt')
    pd.DataFrame(history).to_csv(folder/'historial.csv',index=False)
    p,_=evaluate_tensor(model,torch.as_tensor(cache['xv'],device=DEVICE))
    reloaded=MLP(28,ARQUITECTURAS[name],.2).to(DEVICE)
    reloaded.load_state_dict(torch.load(folder/'modelo.pt',map_location='cpu',weights_only=True)['state_dict'])
    again,_=evaluate_tensor(reloaded,torch.as_tensor(cache['xv'],device=DEVICE))
    delta=float(np.max(abs(p-again)));assert delta<=1e-7
    pred=pd.DataFrame({'row_index':cache['valid'],'ID':cache['valid_ids'],'RECARGA':cache['valid_y'],'fold':f,'p_student':check_probability(p)})
    pred.to_csv(folder/'predicciones.csv',index=False,float_format='%.17g')
    receipt={'status':'complete','context_token':token,'arquitectura':name,'fold':f,'semilla':seed,
        'parametros':PARAMETROS_ESPERADOS[name],'epocas':56,'inicializacion_sha256':initial,
        'fit_indices_sha256':hash_indices(cache['fit']),'preprocesador_path':rel(cache['pre']),
        'preprocesador_sha256':cache['pre_sha'],'ajuste_con_diagnosticos_s':seconds,'max_delta_recarga':delta,
        'modelo_bytes':(folder/'modelo.pt').stat().st_size,'preprocesador_bytes':cache['pre'].stat().st_size,
        'artifact_hashes':{n:digest(folder/n) for n in ['modelo.pt','historial.csv','predicciones.csv']}}
    save(folder/'resultado.json',receipt);registry=load(run/'registro.json');registry[key].update(status='complete',sha256=digest(folder/'resultado.json'));save(run/'registro.json',registry)
    del model,reloaded,opt,xt,yr,pt,qt;gc.collect();torch.cuda.empty_cache()
    print(key,'completo',round(seconds,2),'s',flush=True);return receipt

def ejecutar(run):
    run=Path(run);plan=load(run/'plan.json')
    for p,h in plan['source_hashes'].items():assert digest(ROOT/p)==h,p
    data,fold,cfg,targets,sources=leer();assert sources==plan['sources'];hardware();runtime=runtime15()
    with bloqueo(PHASE/'00_resultados'):
        rows=[]
        for f in range(1,6):
            cache=cargar_fold(data,fold,targets,f);cache.update(valid_ids=data.ID.iloc[cache['valid']].to_numpy(),valid_y=data.RECARGA.iloc[cache['valid']].to_numpy())
            for seed in SEMILLAS:
                orders=recuperar_ordenes(run,cache,f,seed)
                for name in ['MLP_M','MLP_L']:rows.append(ajustar(run,name,f,seed,cache,orders,runtime))
                del orders
        assert len(rows)==30 and len(load(run/'registro.json'))==30
        pd.DataFrame([{k:v for k,v in r.items() if k!='artifact_hashes'} for r in rows]).to_csv(run/'metricas_costos.csv',index=False)
        assert snapshot4()==load(run/'SUB004_protegido.json')
        save(run/'estado.json',{'status':'entrenamiento_completo','ajustes_nuevos':30,'teachers_nuevos':0,'fin_utc':ahora()})
    return run
