"""Reoptimización selectiva: 23 configuraciones cerradas; solo desarrollo."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
from importlib.metadata import version
import gc
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT/'11_Reoptimizacion_de_modelos'
FE = ROOT/'10_Feature_engineering'
sys.path.insert(0, str(FE/'soporte'))
from combinacion_features import read_inputs as read_fe, SCREEN, BLEND, GLOBAL, PROVISIONAL
from screening_features import (MLP_CONFIG, validate_receipt, artifacts, index_hash,
    probability, digest, load_json, save_json, relative, seed_everything, simple_metrics)
from feature_engineering import FeatureConfig, feature_names, transform_features
from blending_componentes import score

COMBINATIONS = FE/'00_resultados/FE_COMBINACION_20261130_215335_671010'
MAXIMUM = 'E_C_CAT_F04_F06__MLPS_F03_F07'
META = ['row_index','ID','RECARGA','EDAD','ANTIG','fold']
BASELINES = {
    'CAT_07_F06': ('CAT_07', ['F06'], .919749611199),
    'CAT_F04_F06': ('CAT_07', ['F04','F06'], .919797243368),
    'XGBP_06_F04': ('XGBP_06', ['F04'], .919644163291),
    'LGB_06_F06': ('LGB_06', ['F06'], .919377090023),
    'MLPS_F03_F07': ('MLP_S', ['F03','F07'], .917510976428),
    'MLPS_F06_F07': ('MLP_S', ['F06','F07'], .917764721020),
}
CHANGES = {
    'CAT_07': [('CAT_R01',{'depth':5}),('CAT_R02',{'depth':7}),
        ('CAT_R03',{'iterations':900}),('CAT_R04',{'l2_leaf_reg':10}),('CAT_R05',{'rsm':.8})],
    'XGBP_06': [('XGBP_R01',{'max_depth':5}),('XGBP_R02',{'max_depth':7}),
        ('XGBP_R03',{'reg_lambda':20}),('XGBP_R04',{'colsample_bynode':1.0})],
    'LGB_06': [('LGB_R01',{'num_leaves':20}),('LGB_R02',{'num_leaves':48}),
        ('LGB_R03',{'min_child_samples':200})],
    'MLP_S': [('MLPS_R01',{'weight_decay':.001}),('MLPS_R02',{'dropout':.20}),
        ('MLPS_R03',{'learning_rate':.0005})],
}


def specifications():
    rows=[]
    for ref,(base,families,_) in BASELINES.items():
        for variant,change in CHANGES[base]:
            rows.append({'id':variant+'_'+'_'.join(families),'variante':variant,
                'modelo_base':base,'referencia':ref,'families':families,'change':change,
                'features':feature_names(FeatureConfig(tuple(families),'add'))})
    assert len(rows)==23 and len({r['id'] for r in rows})==23
    assert sum(r['modelo_base']=='MLP_S' for r in rows)==6
    return rows


def check_parameters(params):
    expected={'CAT_07':{'iterations':600,'learning_rate':.05,'depth':6,'l2_leaf_reg':3,
        'task_type':'CPU','boosting_type':'Plain','grow_policy':'SymmetricTree','random_seed':42},
        'XGBP_06':{'n_estimators':300,'num_parallel_tree':5,'max_depth':6,'learning_rate':.05,
        'subsample':.8,'colsample_bynode':.8,'reg_lambda':10,'min_child_weight':1,'device':'cuda'},
        'LGB_06':{'n_estimators':300,'learning_rate':.05,'num_leaves':31,'min_child_samples':100,
        'reg_lambda':5,'device_type':'cpu','deterministic':True}}
    for base,values in expected.items():
        for key,value in values.items():assert params[base][key]==value,(base,key)
    assert MLP_CONFIG['architectures']['MLP_S']=={'hidden':[64,32],'dropout':.1}
    for k,v in {'learning_rate':.001,'weight_decay':.0001,'batch_size':512,
                'max_epochs':150,'patience':15}.items():assert MLP_CONFIG[k]==v,k


def read_inputs():
    data,assignment,folds,inner,params,sources,screen,_,_,blend,*_=read_fe()
    check_parameters(params)
    cm=load_json(COMBINATIONS/'manifiesto_entrenamiento.json')
    ca=load_json(COMBINATIONS/'manifiesto_analisis.json')
    assert cm['status']==ca['status']=='complete'
    assert digest(COMBINATIONS/'manifiesto_entrenamiento.json')==ca['training_manifest_sha256']
    for field in ['sources','code_hashes']:
        for name,h in cm[field].items():assert digest(ROOT/name)==h,name
    for name,h in ca['code_hashes'].items():assert digest(ROOT/name)==h,name
    for manifest in [cm,ca]:
        for name,h in manifest['artifact_hashes'].items():assert digest(COMBINATIONS/name)==h,name
    def checked_csv(folder,name,manifest):
        path=folder/name;assert digest(path)==manifest['artifact_hashes'][name]
        sources[relative(path)]=digest(path)
        return pd.read_csv(path,float_precision='round_trip')
    new=checked_csv(COMBINATIONS,'predicciones_oof.csv',cm)
    combos=checked_csv(COMBINATIONS,'predicciones_ensembles.csv',ca)
    sc=load_json(SCREEN/'configuraciones.json');cc=load_json(COMBINATIONS/'configuraciones.json')
    for config in [sc,cc]:
        assert config['parameters_boosters']==params and config['parameters_mlp']==MLP_CONFIG
    for frame in [new,combos,screen,blend]:
        for col in META:np.testing.assert_array_equal(frame[col],screen[col])
    probs={name:(new if name in new else screen)[name].to_numpy(dtype=np.float64)
           for name in [*BASELINES,'MLP_S_F07']}
    for name,(_,_,expected) in BASELINES.items():
        assert np.isclose(score(data,probs[name])[0]['auc_cv_media'],expected,rtol=0,atol=1e-12)
    probs.update({GLOBAL:blend[GLOBAL].to_numpy(),PROVISIONAL:blend[PROVISIONAL].to_numpy(),
                  MAXIMUM:combos[MAXIMUM].to_numpy()})
    for name,v in [(GLOBAL,.9189879136863282),(PROVISIONAL,.919920716528),(MAXIMUM,.919998463691)]:
        assert np.isclose(score(data,probs[name])[0]['auc_cv_media'],v,atol=1e-12,rtol=0)
    np.testing.assert_allclose(probs[MAXIMUM],.85*probs['CAT_F04_F06']+.15*probs['MLPS_F03_F07'],atol=1e-15,rtol=0)
    for path in [SCREEN/'configuraciones.json',COMBINATIONS/'configuraciones.json',
                 COMBINATIONS/'manifiesto_entrenamiento.json',COMBINATIONS/'manifiesto_analisis.json']:
        sources[relative(path)]=digest(path)
    return data,assignment,folds,inner,params,sources,probs


def candidate_parameters(spec,params):
    base=deepcopy(MLP_CONFIG if spec['modelo_base']=='MLP_S' else params[spec['modelo_base']])
    if spec['modelo_base']=='MLP_S':
        base['architectures']={'MLP_S':deepcopy(MLP_CONFIG['architectures']['MLP_S'])}
        for k,v in spec['change'].items():
            if k=='dropout':base['architectures']['MLP_S']['dropout']=v
            else:base[k]=v
    else:base.update(spec['change'])
    return base


def neural_runtime(config):
    """Instancia aislada del módulo histórico; no muta CONFIG ni archivos de fase 08."""
    path=ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py'
    module_spec=importlib.util.spec_from_file_location('_mlp_reopt_runtime',path)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    module.CONFIG=deepcopy(config)
    return module


def tree_fit(spec,fold,x,y,fit,valid,parameters,folder):
    requested=deepcopy(parameters);p=deepcopy(parameters)
    if p.get('missing')=='nan':p['missing']=np.nan
    model={'CAT_07':CatBoostClassifier,'XGBP_06':XGBClassifier,'LGB_06':LGBMClassifier}[spec['modelo_base']](**p)
    start=perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t=perf_counter();model.fit(x.iloc[fit],y.iloc[fit]);seconds=perf_counter()-t
        t=perf_counter();pf=probability(model,x.iloc[fit]);pv=probability(model,x.iloc[valid]);prediction=perf_counter()-t
        joblib.dump(model,folder/'modelo.joblib');again=probability(joblib.load(folder/'modelo.joblib'),x.iloc[valid])
    np.testing.assert_array_equal(again,pv)
    if spec['modelo_base']=='CAT_07':
        effective=model.get_all_params();device=effective['task_type']
        assert device=='CPU' and model.tree_count_==p['iterations']
        for k in ['depth','l2_leaf_reg','boosting_type','grow_policy','random_seed','rsm']:
            if k in p:
                if isinstance(p[k],(int,float)):assert np.isclose(effective[k],p[k],rtol=1e-7,atol=1e-8),k
                else:assert effective[k]==p[k],k
    elif spec['modelo_base']=='XGBP_06':
        effective=json.loads(model.get_booster().save_config());device=effective['learner']['generic_param']['device']
        assert device.startswith('cuda') and model.get_booster().num_boosted_rounds()==p['n_estimators']
    else:
        effective=model.booster_.params;device=effective['device_type']
        assert device=='cpu' and effective['deterministic'] and model.n_estimators_==p['n_estimators']
    save_json(folder/'parametros_efectivos.json',effective);save_json(folder/'parametros_solicitados.json',requested)
    return pv,{'auc_ajuste':float(roc_auc_score(y.iloc[fit],pf)),'segundos_ajuste':seconds,
        'segundos_prediccion':prediction,'segundos_totales':perf_counter()-start,'dispositivo':device,
        'recarga_modelo_max_diferencia':float(np.max(np.abs(again-pv))),
        'warnings':[{'tipo':w.category.__name__,'mensaje':str(w.message)} for w in caught]},[
        'modelo.joblib','parametros_efectivos.json','parametros_solicitados.json']


def neural_fit(spec,fold,x,y,fit,valid,internal,out,folder,device,token,parameters):
    module=neural_runtime(parameters);arch=parameters['architectures']['MLP_S']
    if (folder/'seleccion.json').exists():selected=validate_receipt(folder,'seleccion.json',token)
    else:
        temp_parent=out/'00_temporal';temp_parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=temp_parent) as temp:
            epochs,executed,best,seconds,_=module.fit_selection(spec['id'],arch,fold,x,y.to_numpy(),internal,Path(temp),device)
            source=Path(temp)/'modelos'/spec['id']/f'fold_{fold}'
            assert out.resolve() in source.resolve().parents and out.resolve() in folder.resolve().parents
            shutil.copytree(source,folder,dirs_exist_ok=True)
        selected={'context_token':token,'epocas_seleccionadas':epochs,'epocas_ejecutadas_internas':executed,
            'mejor_loss_interna':best,'segundos_seleccion':seconds,
            'limite_epocas_alcanzado':executed==parameters['max_epochs'],
            'inner_fit_sha256':index_hash(internal[0]),'inner_validation_sha256':index_hash(internal[1]),
            'artifact_hashes':artifacts(folder,['seleccion_interna.pt','preprocesador_interno.joblib','historial_interno.csv'])}
        save_json(folder/'seleccion.json',selected)
    assert selected['inner_fit_sha256']==index_hash(internal[0]) and selected['inner_validation_sha256']==index_hash(internal[1])
    pv,stats,_=module.fit_refit(spec['id'],arch,fold,selected['epocas_seleccionadas'],x,y.to_numpy(),fit,valid,out,spec['features'],device)
    stats.update({k:v for k,v in selected.items() if k not in ['context_token','artifact_hashes']})
    stats.update(segundos_ajuste=stats['segundos_seleccion']+stats['segundos_reajuste'],
        semilla_seleccion=parameters['selection_seed_base']+fold,semilla_reajuste=parameters['refit_seed_base']+fold,
        dispositivo=str(device),warnings=[])
    stats['segundos_totales']=stats['segundos_ajuste']+stats['segundos_prediccion']
    save_json(folder/'parametros_solicitados.json',parameters)
    return pv,stats,['seleccion.json','seleccion_interna.pt','preprocesador_interno.joblib','historial_interno.csv',
        'modelo.pt','preprocesador.joblib','historial_reajuste.csv','parametros_solicitados.json']


def code_hashes():
    files=[*sorted((PHASE/'soporte').glob('*.py')),FE/'soporte/feature_engineering.py',
        FE/'soporte/screening_features.py',FE/'soporte/combinacion_features.py',FE/'soporte/blending_componentes.py',
        FE/'soporte/diagnostico_features.py',ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py',
        ROOT/'08_Benchmark_MLP/soporte/aporte_mlp_s.py',ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']
    return {relative(p):digest(p) for p in files}


def train(out=None):
    started=perf_counter();data,assignment,folds,inner,params,sources,_=read_inputs()
    assert torch.cuda.is_available(),'CUDA histórica no disponible; no se cambia backend silenciosamente.'
    torch.set_num_threads(4);seed_everything(42);device=torch.device('cuda')
    specs=specifications()
    config={'specs':{s['id']:{**s,'parameters':candidate_parameters(s,params)} for s in specs},
        'historical_parameters':params,'historical_mlp':MLP_CONFIG,'budget':{'configurations':23,
        'external_fits':115,'neural_selections':30,'total_fits':145,'new_ensembles':46},
        'weights':{'booster':.85,'MLP':.15},'practical_auc_delta':.00005,'favorable_folds':4,
        'no_simultaneous_retuning_in_blend':True,'threads':4}
    codes=code_hashes();token=sha256(json.dumps({'config':config,'sources':sources,'code':codes},sort_keys=True).encode()).hexdigest()
    if out is None:
        out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('REOPT_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
        save_json(out/'configuraciones.json',config)
        save_json(out/'manifiesto_entrenamiento.json',{'status':'running','context_token':token,'sources':sources,
            'code_hashes':codes,'created_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(data),
            'holdout_used':False,'kaggle_test_used':False,'original_full_train_used':False,'baseline_retrained':False,
            'submission_performed':False,'gpu':torch.cuda.get_device_name(0),'failures':[],
            'versions':{n:version(n) for n in ['torch','numpy','pandas','xgboost','catboost','lightgbm','scikit-learn']}})
        arrays={f'fold_{f}_{key}':ix for f,(a,b) in enumerate(folds,1) for key,ix in [('fit',a),('validation',b)]}
        arrays.update({f'fold_{f}_inner_{key}':ix for f,(a,b) in inner.items() for key,ix in [('fit',a),('validation',b)]})
        np.savez_compressed(out/'particiones.npz',**arrays)
    else:
        out=Path(out);assert load_json(out/'manifiesto_entrenamiento.json')['context_token']==token
        assert load_json(out/'configuraciones.json')==config
    oof=data[['ID','RECARGA','EDAD','ANTIG']].copy();oof.insert(0,'row_index',np.arange(len(data)));oof['fold']=assignment
    matrices={};current=None;fold=None
    try:
        for spec in specs:
            current=spec['id'];key=tuple(spec['families'])
            if key not in matrices:matrices[key]=transform_features(data,FeatureConfig(key,'add'))
            frame=matrices[key];assert list(frame.columns)==spec['features'] and len(frame)==117043
            assert not {'ID','RECARGA','fold'}&set(frame.columns)
            x=frame.to_numpy(dtype=np.float64) if spec['modelo_base']=='MLP_S' else frame
            parameters=config['specs'][current]['parameters'];p=np.full(len(data),np.nan)
            for fold,(fit,valid) in enumerate(folds,1):
                folder=out/'modelos'/current/f'fold_{fold}';folder.mkdir(parents=True,exist_ok=True)
                if (folder/'resultado.json').exists():
                    r=validate_receipt(folder,'resultado.json',token);z=np.load(folder/'predicciones.npz')
                    for c,v in [('row_index',valid),('ID',data.ID.iloc[valid]),('RECARGA',data.RECARGA.iloc[valid]),('fold',np.full(len(valid),fold))]:np.testing.assert_array_equal(z[c],v)
                    pv=z['probabilidad'];print(current,fold,'recuperado',flush=True)
                else:
                    if spec['modelo_base']=='MLP_S':pv,stats,files=neural_fit(spec,fold,x,data.RECARGA,fit,valid,inner[fold],out,folder,device,token,parameters)
                    else:pv,stats,files=tree_fit(spec,fold,x,data.RECARGA,fit,valid,parameters,folder)
                    metric=simple_metrics(data.RECARGA.iloc[valid].to_numpy(),pv)
                    row={'id':current,'modelo_base':spec['modelo_base'],'referencia':spec['referencia'],'fold':fold,
                        'n_ajuste':len(fit),'n_validacion':len(valid),'n_predictores':frame.shape[1],
                        'auc_validacion':metric['roc_auc'],'log_loss':metric['log_loss'],'brier_score':metric['brier_score'],**stats}
                    row['brecha_auc']=row['auc_ajuste']-row['auc_validacion']
                    np.savez_compressed(folder/'predicciones.npz',row_index=valid,ID=data.ID.iloc[valid].to_numpy(),
                        RECARGA=data.RECARGA.iloc[valid].to_numpy(),fold=np.full(len(valid),fold),probabilidad=pv)
                    r={'context_token':token,'fit_index_sha256':index_hash(fit),'valid_index_sha256':index_hash(valid),
                        'metrics':row,'artifact_hashes':artifacts(folder,files+['predicciones.npz'])}
                    save_json(folder/'resultado.json',r);print(current,fold,f"AUC={row['auc_validacion']:.9f}",flush=True)
                assert r['fit_index_sha256']==index_hash(fit) and r['valid_index_sha256']==index_hash(valid)
                assert np.isfinite(pv).all() and ((pv>=0)&(pv<=1)).all();p[valid]=pv
                gc.collect();torch.cuda.empty_cache()
            assert np.isfinite(p).all();oof[current]=p;oof.to_csv(out/'predicciones_oof.csv',index=False,float_format='%.17g')
        for name,h in sources.items():assert digest(ROOT/name)==h,name
        receipts=list((out/'modelos').glob('*/fold_*/resultado.json'));selectors=list((out/'modelos').glob('*/fold_*/seleccion.json'))
        assert len(receipts)==115 and len(selectors)==30
        m=load_json(out/'manifiesto_entrenamiento.json');m.update(status='complete',external_fits_verified=115,
            neural_selections_verified=30,last_invocation_seconds=perf_counter()-started,completed_at_utc=datetime.now(timezone.utc).isoformat())
        m['artifact_hashes']={p.relative_to(out).as_posix():digest(p) for p in [*receipts,*selectors,out/'configuraciones.json',out/'particiones.npz',out/'predicciones_oof.csv']}
        save_json(out/'manifiesto_entrenamiento.json',m)
    except BaseException as exc:
        m=load_json(out/'manifiesto_entrenamiento.json');m['status']='interrupted'
        m['failures'].append({'id':current,'fold':fold,'type':type(exc).__name__,'message':str(exc),
            'at_utc':datetime.now(timezone.utc).isoformat()});save_json(out/'manifiesto_entrenamiento.json',m)
        raise
    return out


def get_or_run(run_id=None,new=False):
    from analisis_reoptimizacion import analyze,verify
    if run_id:
        out=PHASE/'00_resultados'/run_id;assert out.resolve().parent==(PHASE/'00_resultados').resolve()
    else:
        previous=sorted((PHASE/'00_resultados').glob('REOPT_*/manifiesto_entrenamiento.json'))
        out=previous[-1].parent if previous and not new else None
    if out is None or load_json(out/'manifiesto_entrenamiento.json')['status']!='complete':out=train(out)
    if not (out/'manifiesto_analisis.json').exists():analyze(out)
    verify(out,reload_models=not (out/'metricas_reproduccion.csv').exists())
    return out
