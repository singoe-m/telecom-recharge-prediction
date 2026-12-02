"""Prueba fija de 45 students; no selección, early stopping ni nuevos teachers."""
from pathlib import Path
from copy import deepcopy
from time import perf_counter
from hashlib import sha256
import gc
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from contexto import (ROOT,PHASE,MLP,FeatureConfig,transform_features,preprocess_fit,transform,
    evaluate_tensor,synchronize,seed_everything,load,save,digest,hash_indices,hash_obj,rel,
    ahora,bloqueo,snapshot_sub,read_csv,check_probability,verificar_recibo)
from teachers_internos import hardware
from fuentes_students import TEACHERS,leer_targets,referencias
from perdida_kd import verificar_equivalencia,target_combinado

CONFIGURACIONES={'KD_00_SUPERVISED':0.,'KD_01_HYBRID':.5,'KD_02_PURE':1.}
SEMILLAS=(20001,20002,20003)
EPOCAS=56
DEVICE=torch.device('cuda')

def hash_tensor(t):
    a=t.detach().cpu().contiguous().numpy()
    return sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()

def hash_modelo(model):
    return hash_obj({k:hash_tensor(v) for k,v in model.state_dict().items()})

def estado_rng():
    return {'cpu':hash_tensor(torch.get_rng_state()),'cuda':hash_tensor(torch.cuda.get_rng_state())}

def preparar_students(nombre='KD_STUDENTS_01',teacher_run=TEACHERS):
    assert Path(nombre).name==nombre and nombre not in ('.','..')
    data,assignment,cfg,targets,sources=leer_targets(teacher_run)
    refs,reference_sources=referencias(data,assignment,cfg);env=hardware()
    teacher_env=load(Path(teacher_run)/'entorno.json')
    assert env['versiones']==teacher_env['versiones']
    n1=next(c for c in cfg['components'] if c['alias']=='N1');params=n1['parametros']
    assert params['architectures']['MLP_S']=={'hidden':[64,32],'dropout':.2}
    assert params['learning_rate']==.001 and params['weight_decay']==.0001 and params['batch_size']==512
    assert len(n1['features'])==28 and n1['propuesta_reajuste_posterior']['epocas_fijas']==EPOCAS
    code={rel(Path(__file__).parent/name):digest(Path(__file__).parent/name) for name in
          ['fuentes_students.py','perdida_kd.py','students.py','evaluacion_students.py']}
    code[rel(PHASE/'tests/test_perdida.py')]=digest(PHASE/'tests/test_perdida.py')
    frozen={'sources':sources,'reference_sources':reference_sources,'source_hashes':code,
        'parameters_N1':params,'features':n1['features'],'epochs':EPOCAS,'seeds':SEMILLAS,
        'configurations':CONFIGURACIONES,'temperature':1,'budget_students':45,
        'teacher_run':rel(teacher_run),'teacher_context_token':load(Path(teacher_run)/'plan_congelado.json')['context_token'],
        'versions':env['versiones'],'gpu':env['gpu'],'threads':4,
        'validation_policy':'Sin acceso al fold externo durante épocas; última época 56',
        'training_target_policy':'Solo targets del contexto externo correspondiente; referencias OOF excluidas del fit'}
    token=hash_obj(frozen);run=PHASE/'00_resultados'/nombre
    if run.exists():
        assert load(run/'plan_congelado.json')['context_token']==token,'Fuentes/configuración cambiadas; no mezclar ajustes.'
        return run
    for path in (PHASE/'00_resultados').glob('*/registro_students.json'):
        if load(path):raise RuntimeError(f'Ya hay students en {path.parent.name}; reanudar esa ejecución.')
    run.mkdir(parents=True,exist_ok=False)
    save(run/'plan_congelado.json',{'context_token':token,'created_utc':ahora(),**frozen})
    save(run/'entorno.json',env);save(run/'proteccion_SUB004.json',snapshot_sub())
    refs.to_csv(run/'referencias_oof.csv',index=False,float_format='%.17g')
    save(run/'prueba_unitaria_loss.json',verificar_equivalencia())
    save(run/'registro_students.json',{})
    save(run/'manifiesto.json',{'status':'preparado','context_token':token,'teacher_fits_adicionales':0,
        'student_fits_previstos':45,'referencias_oof_sha256':digest(run/'referencias_oof.csv'),
        'modelos_oficiales':'Solo última época; sin ensemble de semillas'})
    return run

def verificar_plan_students(run):
    run=Path(run);p=load(run/'plan_congelado.json')
    data,assignment,cfg,targets,sources=leer_targets(ROOT/p['teacher_run'])
    assert sources==p['sources']
    for path,h in {**p['source_hashes'],**p['reference_sources']}.items():assert digest(ROOT/path)==h,path
    assert snapshot_sub()==load(run/'proteccion_SUB004.json')
    assert digest(run/'referencias_oof.csv')==load(run/'manifiesto.json')['referencias_oof_sha256']
    assert p['seeds']==list(SEMILLAS) and p['configurations']==CONFIGURACIONES and p['epochs']==56
    assert p['temperature']==1 and p['budget_students']==45
    assert hardware()['versiones']==p['versions']
    return p,data,assignment,targets

def preparar_fold(run,plan,x,data,assignment,outer):
    fit=np.flatnonzero(assignment!=outer);valid=np.flatnonzero(assignment==outer)
    assert set(data.ID.iloc[fit]).isdisjoint(set(data.ID.iloc[valid]))
    folder=run/'preprocesamiento'/f'F{outer}';folder.mkdir(parents=True,exist_ok=True)
    token=hash_obj({'context':plan['context_token'],'outer_fold':outer,'fit_indices':hash_indices(fit),
                    'fit_ids':hash_indices(data.ID.iloc[fit]),'features':plan['features']})
    if (folder/'resultado.json').exists():
        receipt=verificar_recibo(folder,token);pipeline=joblib.load(folder/'preprocesador.joblib')
        xf=transform(pipeline,x.iloc[fit].to_numpy(dtype=np.float64))
    else:
        pipeline,xf=preprocess_fit(x.iloc[fit].to_numpy(dtype=np.float64))
        assert int(pipeline[-1].n_samples_seen_)==len(fit)
        joblib.dump(pipeline,folder/'preprocesador.joblib')
        receipt={'status':'complete','context_token':token,'outer_fold':outer,'fit_rows':len(fit),
            'fit_indices_sha256':hash_indices(fit),'fit_ids_sha256':hash_indices(data.ID.iloc[fit]),
            'features':plan['features'],'artifact_hashes':{'preprocesador.joblib':digest(folder/'preprocesador.joblib')}}
        save(folder/'resultado.json',receipt)
    assert receipt['fit_indices_sha256']==hash_indices(fit) and int(pipeline[-1].n_samples_seen_)==len(fit)
    xv=transform(pipeline,x.iloc[valid].to_numpy(dtype=np.float64))
    return fit,valid,xf,xv,folder

def epoch_pareada(model,optimizer,x,y_soft):
    """Orden y actualización de epoch_fit original; añade huellas sin consumir RNG."""
    model.train();rng_start=estado_rng()
    order=torch.randperm(len(x),device=x.device);order_hash=hash_tensor(order)
    accumulated=torch.zeros((),device=x.device)
    for start in range(0,len(x),512):
        ix=order[start:start+512]
        optimizer.zero_grad(set_to_none=True)
        loss=nn.functional.binary_cross_entropy_with_logits(model(x[ix]),y_soft[ix])
        loss.backward();optimizer.step();accumulated+=loss.detach()*len(ix)
    value=float((accumulated/len(x)).item())
    if not np.isfinite(value):raise FloatingPointError('Pérdida no finita; no seleccionar otra época ni cambiar hiperparámetros.')
    return value,{'order_sha256':order_hash,'rng_start':rng_start,'rng_end':estado_rng()}

@torch.no_grad()
def perdidas_ajuste(model,x,y_real,p_teacher,alpha):
    """Solo entrenamiento, modo eval; una pasada calcula ambos objetivos sin Dropout."""
    model.eval();logits=torch.cat([model(x[i:i+8192]) for i in range(0,len(x),8192)])
    assert torch.isfinite(logits).all().item()
    hard=float(nn.functional.binary_cross_entropy_with_logits(logits,y_real).item())
    soft=float(nn.functional.binary_cross_entropy_with_logits(logits,p_teacher).item())
    return hard,soft,(1-alpha)*hard+alpha*soft

def ajustar_student(run,plan,data,assignment,target,outer,seed,name,xf,xv,fit,valid,pre_folder):
    alpha=CONFIGURACIONES[name];folder=run/'modelos'/name/f's{seed}'/f'F{outer}'
    key=f'{name}/s{seed}/F{outer}';registry=load(run/'registro_students.json')
    target_path=ROOT/next(v for v in load(ROOT/plan['teacher_run']/'datasets_destilacion/manifiesto.json')['contextos'] if v['outer_fold']==outer)['dataset']
    token=hash_obj({'context':plan['context_token'],'name':name,'seed':seed,'fold':outer,
        'target_sha256':digest(target_path),'fit_indices':hash_indices(fit),'valid_indices':hash_indices(valid),
        'preprocessor_sha256':digest(pre_folder/'preprocesador.joblib')})
    if (folder/'resultado.json').exists():
        receipt=verificar_recibo(folder,token);assert key in registry
        registry[key].update(status='complete',resultado_sha256=digest(folder/'resultado.json'))
        save(run/'registro_students.json',registry)
        print(key,'recuperado y verificado',flush=True);return receipt
    if key in registry:raise RuntimeError(f'{key}: intento interrumpido sin recibo. No repetir automáticamente un ajuste.')
    if folder.exists() and any(folder.iterdir()):raise RuntimeError(f'{key}: archivos sin recibo verificable; revisar sin sobrescribir.')
    assert len(registry)<45
    folder.mkdir(parents=True,exist_ok=True)
    registry[key]={'status':'iniciado','context_token':token,'started_utc':ahora()};save(run/'registro_students.json',registry)
    np.testing.assert_array_equal(target.row_index,fit);np.testing.assert_array_equal(target.ID,data.ID.iloc[fit])
    assert target.outer_fold.eq(outer).all() and set(target.ID).isdisjoint(set(data.ID.iloc[valid]))
    seed_everything(seed);params=plan['parameters_N1'];architecture=params['architectures']['MLP_S']
    model=MLP(28,**architecture).to(DEVICE)
    optimizer=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=params['weight_decay'])
    assert optimizer.state_dict()['state']=={}
    initialization=hash_modelo(model);optimizer_initial=hash_obj(optimizer.state_dict());rng_initial=estado_rng()
    xt=torch.as_tensor(xf,device=DEVICE)
    yr=torch.as_tensor(data.RECARGA.iloc[fit].to_numpy(),dtype=torch.float32,device=DEVICE)
    pt=torch.as_tensor(target.p_teacher.to_numpy(),dtype=torch.float32,device=DEVICE)
    y_soft=target_combinado(yr,pt,alpha)
    assert torch.isfinite(y_soft).all().item() and bool(((y_soft>=0)&(y_soft<=1)).all().item())
    histories=[];trace=[];synchronize(DEVICE);start=perf_counter()
    for epoch in range(1,57):
        begin=perf_counter();online,rng=epoch_pareada(model,optimizer,xt,y_soft);synchronize(DEVICE)
        fit_seconds=perf_counter()-begin;begin=perf_counter()
        hard,soft,effective=perdidas_ajuste(model,xt,yr,pt,alpha);synchronize(DEVICE)
        assert estado_rng()==rng['rng_end'],'Los diagnósticos no deben consumir aleatoriedad.'
        diagnostic_seconds=perf_counter()-begin
        histories.append({'configuracion':name,'alpha':alpha,'semilla':seed,'fold':outer,'epoca':epoch,
            'loss_efectiva_online_dropout':online,'BCE_real_ajuste_eval':hard,'BCE_teacher_ajuste_eval':soft,
            'loss_efectiva_ajuste_eval':effective,'segundos_ajuste_epoca':fit_seconds,
            'segundos_diagnostico_epoca':diagnostic_seconds,'segundos_epoca':fit_seconds+diagnostic_seconds})
        trace.append({'epoca':epoch,**rng})
    training_seconds=perf_counter()-start
    # Primer y único acceso de inferencia al fold externo: después de completar 56 épocas.
    checkpoint={'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
        'features':plan['features'],'architecture':architecture,'epoch':56,'seed':seed,'alpha':alpha,
        'fit_indices_sha256':hash_indices(fit),'preprocessor_sha256':digest(pre_folder/'preprocesador.joblib')}
    torch.save(checkpoint,folder/'modelo.pt')
    pd.DataFrame(histories).to_csv(folder/'historial.csv',index=False)
    save(folder/'control_pareado.json',{'inicializacion_sha256':initialization,'optimizer_inicial_sha256':optimizer_initial,
        'rng_inicial':rng_initial,'traza_epocas':trace,'preprocessor_sha256':checkpoint['preprocessor_sha256']})
    xv_tensor=torch.as_tensor(xv,device=DEVICE);begin=perf_counter()
    p,_=evaluate_tensor(model,xv_tensor);synchronize(DEVICE);inference_seconds=perf_counter()-begin
    saved=torch.load(folder/'modelo.pt',map_location='cpu',weights_only=True)
    reloaded=MLP(28,**saved['architecture']).to(DEVICE);reloaded.load_state_dict(saved['state_dict'])
    pipeline=joblib.load(pre_folder/'preprocesador.joblib')
    # Recalcula entradas externas desde las 28 características originales transformadas.
    external_features=transform_features(data.iloc[valid],FeatureConfig(('F03','F07'),'add'))
    x_again=transform(pipeline,external_features.to_numpy(dtype=np.float64))
    np.testing.assert_array_equal(x_again,xv)
    again,_=evaluate_tensor(reloaded,torch.as_tensor(x_again,device=DEVICE))
    delta=float(np.max(np.abs(p-again)));assert delta<=1e-7
    out=data.iloc[valid][['ID','RECARGA','EDAD','ANTIG']].copy();out.insert(0,'row_index',valid)
    out['fold']=outer;out['p_student']=check_probability(p)
    out.to_csv(folder/'predicciones.csv',index=False,float_format='%.17g')
    receipt={'status':'complete','context_token':token,'configuracion':name,'alpha':alpha,'semilla':seed,'fold':outer,
        'epocas':56,'checkpoint_oficial':'ultima_epoca_56','fit_rows':len(fit),'valid_rows':len(valid),
        'fit_indices_sha256':hash_indices(fit),'fit_ids_sha256':hash_indices(data.ID.iloc[fit]),
        'valid_indices_sha256':hash_indices(valid),'target_sha256':digest(target_path),
        'preprocessor_path':rel(pre_folder/'preprocesador.joblib'),'preprocessor_sha256':checkpoint['preprocessor_sha256'],
        'inicializacion_sha256':initialization,'optimizer_inicial_sha256':optimizer_initial,
        'entrenamiento_con_diagnosticos_s':training_seconds,'inferencia_externa_s':inference_seconds,
        'max_delta_recarga':delta,'parametros_entrenables':sum(v.numel() for v in model.parameters() if v.requires_grad),
        'modelo_bytes':(folder/'modelo.pt').stat().st_size,'preprocesador_bytes':(pre_folder/'preprocesador.joblib').stat().st_size,
        'artifact_hashes':{v:digest(folder/v) for v in ['modelo.pt','historial.csv','control_pareado.json','predicciones.csv']}}
    save(folder/'resultado.json',receipt)
    registry=load(run/'registro_students.json');registry[key].update(status='complete',resultado_sha256=digest(folder/'resultado.json'))
    save(run/'registro_students.json',registry)
    del model,reloaded,optimizer,xt,xv_tensor,yr,pt,y_soft;gc.collect();torch.cuda.empty_cache()
    print(key,'completo',round(training_seconds,2),'s',flush=True)
    return receipt

def auditar_parejas(run):
    controls=[]
    for outer in range(1,6):
        for seed in SEMILLAS:
            pair=[load(run/'modelos'/name/f's{seed}'/f'F{outer}'/'control_pareado.json') for name in CONFIGURACIONES]
            for record in pair:assert [r['epoca'] for r in record['traza_epocas']]==list(range(1,57))
            for record in pair[1:]:assert record==pair[0],f'Aleatoriedad no pareada en F{outer}, semilla {seed}'
            controls.append({'fold':outer,'semilla':seed,'tres_inicializaciones_iguales':True,
                'optimizer_inicial_igual':True,'orden_y_rng_dropout_56_epocas_iguales':True,
                'preprocesador_compartido':True,'inicializacion_sha256':pair[0]['inicializacion_sha256']})
    return controls

def ejecutar_students(run):
    run=Path(run)
    with bloqueo(PHASE/'00_resultados'):
        for p in (PHASE/'00_resultados').glob('*/registro_students.json'):
            if p.parent.resolve()!=run.resolve() and load(p):raise RuntimeError('Ya existen students en otra carpeta; no duplicar los 45 ajustes.')
        start=perf_counter();plan,data,assignment,targets=verificar_plan_students(run)
        x=transform_features(data,FeatureConfig(('F03','F07'),'add'));assert list(x.columns)==plan['features']
        records=[]
        for outer in range(1,6):
            fit,valid,xf,xv,pre=preparar_fold(run,plan,x,data,assignment,outer)
            for seed in SEMILLAS:
                for name in CONFIGURACIONES:
                    records.append(ajustar_student(run,plan,data,assignment,targets[outer],outer,seed,name,xf,xv,fit,valid,pre))
                # Verificar cada pareja antes de continuar con más presupuesto.
                pair=[load(run/'modelos'/n/f's{seed}'/f'F{outer}'/'control_pareado.json') for n in CONFIGURACIONES]
                assert pair[0]==pair[1]==pair[2]
        controls=auditar_parejas(run);save(run/'auditoria_parejas.json',controls)
        registry=load(run/'registro_students.json');assert len(registry)==45 and all(v['status']=='complete' for v in registry.values())
        oof_folder=run/'predicciones_oof';oof_folder.mkdir(exist_ok=True)
        for name in CONFIGURACIONES:
            for seed in SEMILLAS:
                chunks=[read_csv(run/'modelos'/name/f's{seed}'/f'F{f}'/'predicciones.csv') for f in range(1,6)]
                oof=pd.concat(chunks,ignore_index=True).sort_values('row_index',kind='stable').reset_index(drop=True)
                np.testing.assert_array_equal(oof.row_index,np.arange(len(data)));np.testing.assert_array_equal(oof.ID,data.ID)
                np.testing.assert_array_equal(oof.RECARGA,data.RECARGA);np.testing.assert_array_equal(oof.fold,assignment)
                assert oof.ID.is_unique;check_probability(oof.p_student)
                oof.to_csv(oof_folder/f'{name}_s{seed}.csv',index=False,float_format='%.17g')
        pd.DataFrame([{k:v for k,v in r.items() if k!='artifact_hashes'} for r in records]).to_csv(run/'metricas_costos_students.csv',index=False)
        assert snapshot_sub()==load(run/'proteccion_SUB004.json')
        m=load(run/'manifiesto.json');m.update(status='entrenamiento_completo',student_fits_completos=45,
            teacher_fits_adicionales=0,tiempo_ultima_invocacion_s=perf_counter()-start,fin_entrenamiento_utc=ahora())
        save(run/'manifiesto.json',m)
    return run
