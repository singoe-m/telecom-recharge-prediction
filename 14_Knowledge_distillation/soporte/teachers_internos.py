"""Diez teachers cross-fitted, 70 componentes como máximo, persistencia incremental."""
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import gc
import json
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from contexto import (ROOT, PHASE, SUB, Protocolo, COMBINACIONES, CORRESPONDENCIA,
    MLP, FeatureConfig, transform_features, seed_everything, preprocess_fit, transform,
    epoch_fit, evaluate_tensor, synchronize, contexto, particion, load, save, digest,
    hash_indices, hash_obj, snapshot_sub, verificar_recibo, read_csv, check_probability,
    ahora, rel, bloqueo)

DEVICE=torch.device('cuda')

def hardware():
    assert torch.cuda.is_available(),'Se requiere CUDA; no cambiar de backend silenciosamente.'
    assert '3070' in torch.cuda.get_device_name(0),'La referencia autorizada es RTX 3070.'
    torch.set_num_threads(4);seed_everything(42)
    return {'gpu':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory,
        'hilos':torch.get_num_threads(),'python':sys.version,'cuda_torch':torch.version.cuda,
        'versiones':{p:version(p) for p in ['numpy','pandas','scikit-learn','torch','catboost','xgboost','lightgbm']},
        'precision':'features float64; MLP float32; blending float64; AMP/TF32 desactivados',
        'determinismo':torch.are_deterministic_algorithms_enabled()}

def preparar(nombre='KD_TEACHERS_01'):
    """Una carpeta estable permite continuar sin crear otros 70 ajustes al reejecutar."""
    assert Path(nombre).name==nombre and nombre not in ('.','..')
    data,assignment,cfg,sources=contexto();env=hardware()
    submanifest=load(SUB/'manifiesto.json')
    reference=load(ROOT/submanifest['evaluation_run']/'plan_congelado.json')
    for name,v in reference['versions'].items():assert env['versiones'][name]==v,(name,v,env['versiones'][name])
    code={rel(PHASE/'soporte'/p):digest(PHASE/'soporte'/p) for p in
          ['contexto.py','teachers_internos.py','reporte_teachers.py']}
    frozen={'protocolo':asdict(Protocolo()),'sources':sources,'code_hashes':code,
        'train_ids_sha256':hash_indices(data.ID),'train_labels_sha256':hash_indices(data.RECARGA),
        'folds_sha256':hash_indices(assignment),'configuracion_teacher':cfg,
        'versiones':env['versiones'],'combinaciones':COMBINACIONES,
        'correspondencia':CORRESPONDENCIA,'hardware':env['gpu']}
    token=hash_obj(frozen);run=PHASE/'00_resultados'/nombre
    if run.exists():
        plan=load(run/'plan_congelado.json');assert plan['context_token']==token,'Configuración/fuentes cambiadas: no mezclar ejecuciones.'
        assert snapshot_sub()==load(run/'proteccion_SUB004.json'),'Cambió SUB_004 desde el inicio del experimento.'
        return run
    for existing in (PHASE/'00_resultados').glob('*/registro_ajustes.json'):
        if load(existing):
            raise RuntimeError(f'Ya existen ajustes en {existing.parent.name}; reanudar esa carpeta, sin iniciar otros 70 ajustes.')
    run.mkdir(parents=True,exist_ok=False)
    save(run/'plan_congelado.json',{'context_token':token,'creado_utc':ahora(),**frozen})
    save(run/'entorno.json',env);save(run/'proteccion_SUB004.json',snapshot_sub())
    indices=pd.DataFrame({'row_index':np.arange(len(data)),'ID':data.ID,'RECARGA':data.RECARGA,'fold':assignment})
    indices.to_csv(run/'indices_canonicos.csv',index=False)
    save(run/'registro_ajustes.json',{})
    save(run/'manifiesto.json',{'status':'preparado','context_token':token,'teachers_previstos':10,
        'ajustes_previstos':70,'student_ajustes_en_este_notebook':0,'holdout_abierto':False,'test_Kaggle_abierto':False,
        'modelos_definitivos_SUB004_cargados':False})
    return run

def verificar_plan(run):
    plan=load(run/'plan_congelado.json');data,assignment,cfg,sources=contexto()
    assert plan['sources']==sources and plan['configuracion_teacher']==cfg
    assert hash_indices(data.ID)==plan['train_ids_sha256']
    assert hash_indices(data.RECARGA)==plan['train_labels_sha256']
    assert hash_indices(assignment)==plan['folds_sha256']
    for path,h in plan['code_hashes'].items():assert digest(ROOT/path)==h,path
    assert snapshot_sub()==load(run/'proteccion_SUB004.json')
    return plan,data,assignment,cfg

def matrices_features(data,cfg):
    """Transformaciones deterministas compartidas, sin ajustar estadísticas globales."""
    result={}
    for c in cfg['components']:
        key=tuple(c['familias'])
        if key not in result:result[key]=transform_features(data,FeatureConfig(key,'add'))
        assert list(result[key].columns)==c['features']
    assert sorted(x.shape[1] for x in result.values())==[18,19,23,28]
    return result

def entrenar_componente(run,teacher,c,data,assignment,features,fit,partition_hash,token):
    a=c['alias'];folder=run/'teachers'/teacher/'modelos'/a
    component_token=hash_obj({'context_token':token,'teacher':teacher,'componente':a,
        'particiones_sha256':partition_hash,'parametros':c['parametros'],'features':c['features']})
    if (folder/'resultado.json').exists():
        receipt=verificar_recibo(folder,component_token)
        assert receipt['fit_indices_sha256']==hash_indices(fit)
        assert receipt['fit_ids_sha256']==hash_indices(data.ID.iloc[fit])
        registry=load(run/'registro_ajustes.json');key=teacher+'/'+a
        assert key in registry and registry[key]['context_token']==component_token
        # Recupera una interrupción entre publicar el recibo y actualizar el registro.
        if registry[key]['status']!='complete':
            registry[key].update(status='complete',resultado_sha256=digest(folder/'resultado.json'))
            save(run/'registro_ajustes.json',registry)
        print(teacher,a,'recuperado y verificado',flush=True);return receipt
    registry=load(run/'registro_ajustes.json');key=teacher+'/'+a
    if key in registry:
        raise RuntimeError(f'{key} tiene un intento sin recibo completo. Se detiene sin duplicar el entrenamiento. Revisar el artefacto interrumpido antes de autorizar su recuperación.')
    assert len(registry)<70,'Se agotó el presupuesto: no iniciar otro ajuste.'
    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError(f'{key} contiene archivos sin recibo verificable; no se sobrescriben ni se entrena de nuevo automáticamente.')
    folder.mkdir(parents=True,exist_ok=True)
    registry[key]={'status':'iniciado','iniciado_utc':ahora(),'context_token':component_token}
    save(run/'registro_ajustes.json',registry)
    # Solo esta selección canónica llega a fit/preprocess_fit.
    x=features.iloc[fit];y=data.RECARGA.iloc[fit].to_numpy()
    assert len(x)==len(fit) and list(x.columns)==c['features']
    assert set(assignment[fit])==set(COMBINACIONES[teacher])
    fit_ids=set(data.ID.iloc[fit]);assert len(fit_ids)==len(fit)
    start=perf_counter();hist=[];files=[];parameters=deepcopy(c['parametros'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if a.startswith('N'):
            seed_everything(20001)
            pipeline,values=preprocess_fit(x.to_numpy(dtype=np.float64))
            assert int(pipeline[-1].n_samples_seen_)==len(fit)
            architecture=parameters['architectures']['MLP_S']
            model=MLP(x.shape[1],**architecture).to(DEVICE)
            optimizer=torch.optim.AdamW(model.parameters(),lr=parameters['learning_rate'],weight_decay=parameters['weight_decay'])
            xt=torch.as_tensor(values,device=DEVICE);yt=torch.as_tensor(y,dtype=torch.float32,device=DEVICE)
            epochs=c['propuesta_reajuste_posterior']['epocas_fijas']
            for epoch in range(1,epochs+1):
                synchronize(DEVICE);begin=perf_counter();loss=epoch_fit(model,optimizer,xt,yt);synchronize(DEVICE)
                hist.append({'epoca':epoch,'loss_online_dropout':loss,'segundos':perf_counter()-begin})
            fit_seconds=perf_counter()-start
            checkpoint={'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                'features':c['features'],'architecture':architecture,'epoch':epochs,'seed':20001,
                'fit_indices_sha256':hash_indices(fit),'fit_ids_sha256':hash_indices(data.ID.iloc[fit]),
                'n_ajuste':len(fit),'teacher':teacher}
            torch.save(checkpoint,folder/'modelo.pt');joblib.dump(pipeline,folder/'preprocesador.joblib')
            pd.DataFrame(hist).to_csv(folder/'historial.csv',index=False)
            files=['modelo.pt','preprocesador.joblib','historial.csv']
            effective={'configuracion':parameters,'epocas':epochs,'semilla':20001,'dispositivo':'cuda',
                       'n_ajuste_preprocesador':len(fit),'imputacion':'median','escalado':'StandardScaler'}
            del xt,yt,optimizer,values,pipeline
        else:
            p=deepcopy(parameters)
            if p.get('missing')=='nan':p['missing']=np.nan
            constructor={'CAT_07':CatBoostClassifier,'XGBP_06':XGBClassifier,'LGB_06':LGBMClassifier}[c['modelo']]
            synchronize(DEVICE);model=constructor(**p);model.fit(x,y);synchronize(DEVICE)
            fit_seconds=perf_counter()-start
            joblib.dump(model,folder/'modelo.joblib');files=['modelo.joblib']
            if a.startswith('C'):
                effective=model.get_all_params();assert model.tree_count_==parameters['iterations']
            elif a=='X1':
                effective=json.loads(model.get_booster().save_config())
                assert effective['learner']['generic_param']['device'].startswith('cuda')
                assert model.get_booster().num_boosted_rounds()==parameters['n_estimators']
            else:
                effective=model.booster_.params;assert model.n_estimators_==parameters['n_estimators']
        save(folder/'parametros_solicitados.json',parameters);save(folder/'parametros_efectivos.json',effective)
    files+=['parametros_solicitados.json','parametros_efectivos.json']
    receipt={'status':'complete','context_token':component_token,'teacher':teacher,'componente':a,
        'fit_folds':list(COMBINACIONES[teacher]),'fit_rows':len(fit),
        'fit_indices_sha256':hash_indices(fit),'fit_ids_sha256':hash_indices(data.ID.iloc[fit]),
        'particiones_sha256':partition_hash,'features':list(x.columns),'ajuste_s':fit_seconds,
        'total_componente_s':perf_counter()-start,'epocas':len(hist) if hist else None,
        'preprocesamiento_ajustado_en':hash_indices(fit) if hist else None,
        'warnings':sorted(set(str(w.message) for w in caught)),
        'artifact_hashes':{name:digest(folder/name) for name in files}}
    save(folder/'resultado.json',receipt)
    registry=load(run/'registro_ajustes.json');registry[key].update(status='complete',resultado_sha256=digest(folder/'resultado.json'))
    save(run/'registro_ajustes.json',registry)
    del model;gc.collect();torch.cuda.empty_cache()
    print(teacher,a,'ajustado',round(fit_seconds,2),'s',flush=True)
    return receipt

def predict_saved(folder,c,frame):
    a=c['alias']
    if a.startswith('N'):
        checkpoint=torch.load(folder/'modelo.pt',map_location='cpu',weights_only=True)
        assert checkpoint['features']==list(frame.columns)
        model=MLP(len(frame.columns),**checkpoint['architecture']).to(DEVICE)
        model.load_state_dict(checkpoint['state_dict'])
        pipeline=joblib.load(folder/'preprocesador.joblib')
        x=torch.as_tensor(transform(pipeline,frame.to_numpy(dtype=np.float64)),device=DEVICE)
        p,_=evaluate_tensor(model,x);del x,model,pipeline
    else:
        model=joblib.load(folder/'modelo.joblib')
        names=model.feature_names_ if a.startswith('C') else model.feature_names_in_
        assert list(names)==list(frame.columns) and list(model.classes_)==[0,1]
        p=model.predict_proba(frame)[:,1].astype(np.float64);del model
    return check_probability(p)

def blending(p):
    """Agrupación exacta de SUB_004 en float64, sin aprender pesos."""
    y=(p.C1.to_numpy()+p.C2.to_numpy()+p.C3.to_numpy())/8
    y=y+p.X1.to_numpy()/5+p.L1.to_numpy()/5+9*(p.N1.to_numpy()+p.N2.to_numpy())/80
    assert y.dtype==np.float64
    return check_probability(y)

def generar_predicciones(run,teacher,data,assignment,cfg,matrices,fit,excluded,token):
    folder=run/'teachers'/teacher;path=folder/'predicciones_excluidas.csv'
    if (folder/'inferencia.json').exists():
        receipt=load(folder/'inferencia.json');assert receipt['context_token']==token
        assert digest(path)==receipt['predicciones_sha256']
        return receipt
    results=data.iloc[excluded][['ID','RECARGA']].copy()
    results.insert(0,'row_index',excluded);results['fold']=assignment[excluded];results['teacher_id']=teacher
    records=[]
    for c in cfg['components']:
        a=c['alias'];x=matrices[tuple(c['familias'])].iloc[excluded];model_folder=folder/'modelos'/a
        synchronize(DEVICE);start=perf_counter();p=predict_saved(model_folder,c,x);synchronize(DEVICE)
        seconds=perf_counter()-start
        synchronize(DEVICE);start=perf_counter();again=predict_saved(model_folder,c,x);synchronize(DEVICE)
        delta=float(np.max(np.abs(p-again)));assert delta<=(1e-7 if a.startswith('N') else 0)
        results[a]=p
        records.append({'componente':a,'inferencia_con_carga_s':seconds,'verificacion_recarga_s':perf_counter()-start,
                        'max_delta_recarga':delta})
    start=perf_counter();results['p_teacher']=blending(results);blend_seconds=perf_counter()-start
    assert set(results.ID).isdisjoint(set(data.ID.iloc[fit]))
    np.testing.assert_array_equal(results.row_index,excluded)
    results.to_csv(path,index=False,float_format='%.17g')
    loaded=read_csv(path)
    for column in ['row_index','ID','RECARGA','fold']:
        np.testing.assert_array_equal(loaded[column],results[column])
    for column in ['C1','C2','C3','X1','L1','N1','N2','p_teacher']:
        np.testing.assert_array_equal(loaded[column],results[column])
    receipt={'context_token':token,'teacher':teacher,'inferencia':records,'blending_s':blend_seconds,
        'filas':len(results),'excluded_ids_sha256':hash_indices(data.ID.iloc[excluded]),
        'predicciones_sha256':digest(path),'tiempos_incluyen_recarga':True}
    save(folder/'inferencia.json',receipt);gc.collect();torch.cuda.empty_cache()
    return receipt

def construir_contextos(run,data,assignment,token):
    folder=run/'datasets_destilacion';folder.mkdir(exist_ok=True);manifest=[]
    for outer in range(1,6):
        external_indices=np.flatnonzero(assignment==outer);external_ids=set(data.ID.iloc[external_indices])
        expected=np.flatnonzero(assignment!=outer);parts=[];origins=[]
        for fold,teacher in sorted(CORRESPONDENCIA[outer].items()):
            fit,excluded=particion(data,assignment,teacher)
            train_ids=set(data.ID.iloc[fit]);target_indices=np.flatnonzero(assignment==fold)
            target_ids=set(data.ID.iloc[target_indices])
            assert train_ids.isdisjoint(external_ids) and train_ids.isdisjoint(target_ids)
            assert set(fit).isdisjoint(external_indices) and set(fit).isdisjoint(target_indices)
            teacher_folder=run/'teachers'/teacher;pred=read_csv(teacher_folder/'predicciones_excluidas.csv')
            assert digest(teacher_folder/'predicciones_excluidas.csv')==load(teacher_folder/'inferencia.json')['predicciones_sha256']
            pred=pred.loc[pred.fold.eq(fold),['row_index','ID','fold','teacher_id','RECARGA','p_teacher']].copy()
            np.testing.assert_array_equal(pred.row_index,target_indices)
            np.testing.assert_array_equal(pred.ID,data.ID.iloc[target_indices])
            np.testing.assert_array_equal(pred.RECARGA,data.RECARGA.iloc[target_indices])
            assert set(pred.ID)==target_ids and set(pred.ID).isdisjoint(external_ids)
            pred.insert(3,'outer_fold',outer);check_probability(pred.p_teacher);parts.append(pred)
            origins.append({'target_fold':fold,'teacher':teacher,'teacher_fit_indices_sha256':hash_indices(fit),
                'target_ids_sha256':hash_indices(pred.ID),'external_ids_sha256':hash_indices(data.ID.iloc[external_indices]),
                'predicciones_sha256':digest(teacher_folder/'predicciones_excluidas.csv')})
        merged=pd.concat(parts,ignore_index=True).sort_values('row_index',kind='stable').reset_index(drop=True)
        np.testing.assert_array_equal(merged.row_index,expected)
        np.testing.assert_array_equal(merged.ID,data.ID.iloc[expected]);assert merged.ID.is_unique
        assert set(merged.ID)==set(data.ID.iloc[expected]) and set(merged.ID).isdisjoint(external_ids)
        path=folder/f'externo_F{outer}.csv';merged.to_csv(path,index=False,float_format='%.17g')
        record={'outer_fold':outer,'filas':len(merged),'dataset':rel(path),'sha256':digest(path),
            'context_token':token,'origenes':origins,'etiquetas_y_orden_verificados':True}
        manifest.append(record)
    assert sum(r['filas'] for r in manifest)==4*len(data)
    save(folder/'manifiesto.json',{'status':'complete','context_token':token,'contextos':manifest,
        'no_columna_OOF_global':True,'observaciones_repetidas_entre_contextos':4})
    return manifest

def ejecutar(run):
    run=Path(run)
    with bloqueo(PHASE/'00_resultados'):
        for existing in (PHASE/'00_resultados').glob('*/registro_ajustes.json'):
            if existing.parent.resolve()!=run.resolve() and load(existing):
                raise RuntimeError('Otra carpeta ya contiene ajustes; no duplicar el presupuesto de la fase.')
        start=perf_counter();plan,data,assignment,cfg=verificar_plan(run);hardware()
        begin=perf_counter();matrices=matrices_features(data,cfg);setup_seconds=perf_counter()-begin
        token=plan['context_token'];componentes=[]
        for teacher in COMBINACIONES:
            seed_everything(42);fit,excluded=particion(data,assignment,teacher)
            folder=run/'teachers'/teacher;folder.mkdir(parents=True,exist_ok=True)
            p=folder/'indices.npz'
            if not p.exists():np.savez_compressed(p,fit=fit,excluded=excluded,fit_ids=data.ID.iloc[fit].to_numpy())
            with np.load(p,allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive['fit'],fit);np.testing.assert_array_equal(archive['excluded'],excluded)
                np.testing.assert_array_equal(archive['fit_ids'],data.ID.iloc[fit])
            for c in cfg['components']:
                componentes.append(entrenar_componente(run,teacher,c,data,assignment,matrices[tuple(c['familias'])],fit,digest(p),token))
            generar_predicciones(run,teacher,data,assignment,cfg,matrices,fit,excluded,token)
            print(teacher,'completo: siete modelos y dos folds excluidos',flush=True)
        begin=perf_counter();contexts=construir_contextos(run,data,assignment,token);context_seconds=perf_counter()-begin
        audit=auditar(run,data,assignment,cfg)
        table=pd.DataFrame([{k:r[k] for k in ['teacher','componente','fit_rows','ajuste_s','total_componente_s','epocas']}
                            for r in componentes])
        table.to_csv(run/'metricas_ajustes_teachers.csv',index=False)
        manifest=load(run/'manifiesto.json')
        manifest.update(status='complete',finalizado_utc=ahora(),ajustes_completos=70,teachers_completos=10,
            configuracion_sha256=digest(run/'plan_congelado.json'),auditoria=audit,
            tiempo_invocacion_s=perf_counter()-start,features_esta_invocacion_s=setup_seconds,
            construir_contextos_esta_invocacion_s=context_seconds,ajuste_total_componentes_s=float(table.ajuste_s.sum()))
        save(run/'manifiesto.json',manifest)
        return run

def auditar(run,data=None,assignment=None,cfg=None):
    """Auditoría independiente de los datasets persistidos y su procedencia por IDs."""
    run=Path(run)
    if data is None:_,data,assignment,cfg=verificar_plan(run)
    token=load(run/'plan_congelado.json')['context_token'];registry=load(run/'registro_ajustes.json')
    assert len(registry)==70 and all(v['status']=='complete' for v in registry.values())
    for teacher in COMBINACIONES:
        fit,excluded=particion(data,assignment,teacher);folder=run/'teachers'/teacher
        with np.load(folder/'indices.npz',allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['fit'],fit);np.testing.assert_array_equal(archive['fit_ids'],data.ID.iloc[fit])
        for c in cfg['components']:
            p=folder/'modelos'/c['alias'];r=load(p/'resultado.json')
            assert digest(p/'resultado.json')==registry[teacher+'/'+c['alias']]['resultado_sha256']
            verificar_recibo(p,registry[teacher+'/'+c['alias']]['context_token'])
            assert r['fit_indices_sha256']==hash_indices(fit) and r['fit_ids_sha256']==hash_indices(data.ID.iloc[fit])
            assert r['particiones_sha256']==digest(folder/'indices.npz')
            assert load(p/'parametros_solicitados.json')==c['parametros']
            if c['alias'].startswith('N'):
                assert r['epocas']==c['propuesta_reajuste_posterior']['epocas_fijas']
                assert r['preprocesamiento_ajustado_en']==hash_indices(fit)
                pipeline=joblib.load(p/'preprocesador.joblib');assert int(pipeline[-1].n_samples_seen_)==len(fit)
        pred=read_csv(folder/'predicciones_excluidas.csv')
        assert digest(folder/'predicciones_excluidas.csv')==load(folder/'inferencia.json')['predicciones_sha256']
        np.testing.assert_array_equal(pred.row_index,excluded);np.testing.assert_array_equal(pred.ID,data.ID.iloc[excluded])
        np.testing.assert_array_equal(pred.RECARGA,data.RECARGA.iloc[excluded])
        assert set(pred.ID).isdisjoint(set(data.ID.iloc[fit]))
        np.testing.assert_array_equal(blending(pred),pred.p_teacher)
    contexts=load(run/'datasets_destilacion/manifiesto.json');assert contexts['context_token']==token
    assert len(contexts['contextos'])==5
    occurrences=np.zeros(len(data),dtype=int)
    for r in contexts['contextos']:
        outer=r['outer_fold'];p=ROOT/r['dataset'];assert digest(p)==r['sha256']
        d=read_csv(p);expected=np.flatnonzero(assignment!=outer)
        np.testing.assert_array_equal(d.row_index,expected);np.testing.assert_array_equal(d.ID,data.ID.iloc[expected])
        np.testing.assert_array_equal(d.RECARGA,data.RECARGA.iloc[expected]);np.testing.assert_array_equal(d.fold,assignment[expected])
        assert d.ID.is_unique and d.outer_fold.eq(outer).all();check_probability(d.p_teacher)
        external_ids=set(data.ID[assignment==outer])
        for fold,t in CORRESPONDENCIA[outer].items():
            selected=d.loc[d.fold.eq(fold)];fit,_=particion(data,assignment,t)
            assert selected.teacher_id.eq(t).all()
            assert set(data.ID.iloc[fit]).isdisjoint(set(selected.ID)|external_ids)
            ref=read_csv(run/'teachers'/t/'predicciones_excluidas.csv')
            np.testing.assert_array_equal(selected.p_teacher,ref.loc[ref.fold.eq(fold),'p_teacher'])
        occurrences[expected]+=1
    assert (occurrences==4).all()
    assert snapshot_sub()==load(run/'proteccion_SUB004.json')
    result={'estado':'PASS','teachers':10,'componentes':70,'contextos':5,'filas_contextos':int(occurrences.sum()),
        'cada_observacion_en_contextos':4,'IDs_indices_etiquetas_alineados':True,'aislamiento_por_conjuntos_IDs':True,
        'preprocesadores_locales_a_tres_folds':True,'blending_float64':True,'presupuesto_respetado':True,
        'SUB004_intacto':True,'holdout_y_test_Kaggle_utilizados':False,'teacher_definitivo_utilizado_para_targets':False}
    save(run/'auditoria_soft_targets.json',result)
    return result
