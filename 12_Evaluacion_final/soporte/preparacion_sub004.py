"""SUB_004: siete ajustes locales y siete finales congelados; sin envío a Kaggle."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import gc
import json
import shutil
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'12_Evaluacion_final';SUB=ROOT/'99_Submissions/SUB_004'
PARENT=ROOT/'11_Reoptimizacion_de_modelos/00_resultados/PESOS_FINAL_20261201_010941_479106'
SOURCE_CONFIG=PARENT/'configuracion_final_recomendada.json'
sys.path.insert(0,str(ROOT/'11_Reoptimizacion_de_modelos/soporte'))
from reoptimizacion import neural_runtime
from feature_engineering import FeatureConfig,transform_features,ORIGINALS
from benchmark_mlp import digest,load_json,save_json,seed_everything

WEIGHTS={'C1':'1/8','C2':'1/8','C3':'1/8','X1':'1/5','L1':'1/5','N1':'9/80','N2':'9/80'}


def rel(p):return Path(p).resolve().relative_to(ROOT).as_posix()
def now():return datetime.now(timezone.utc).isoformat()
def manifest():return load_json(SUB/'manifiesto.json')
def update(**values):
    m=manifest();m.update(values,updated_at_utc=now());save_json(SUB/'manifiesto.json',m);return m
def outdir():return ROOT/manifest()['evaluation_run']
def configuration():return load_json(SUB/'configuracion_final.json')


def snapshot(folder):
    return {rel(p):digest(p) for p in sorted(folder.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


def codes():
    paths=[*sorted((PHASE/'soporte').glob('*.py')),ROOT/'10_Feature_engineering/soporte/feature_engineering.py',
        ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py',ROOT/'11_Reoptimizacion_de_modelos/soporte/reoptimizacion.py']
    return {rel(p):digest(p) for p in paths}


def freeze():
    """No abre, ni calcula hash del holdout antes de persistir configuración y plan."""
    if (SUB/'manifiesto.json').exists():
        m=manifest();assert m['submission_id']=='SUB_004';check_frozen();return outdir()
    assert not SUB.exists(),'SUB_004 ocupado; detener sin sobrescribir.'
    parent=load_json(PARENT/'manifiesto.json');assert parent['status']=='complete' and parent['verification']['status']=='PASS'
    assert digest(SOURCE_CONFIG)==parent['artifact_hashes']['configuracion_final_recomendada.json']
    cfg=load_json(SOURCE_CONFIG);assert cfg['id']=='W00300' and cfg['architecture']=='Completa'
    assert [c['alias'] for c in cfg['components']]==list(WEIGHTS)
    assert 'W00300' in (ROOT/'11_Reoptimizacion_de_modelos/04_conclusiones_ponderaciones.md').read_text(encoding='utf-8')
    for c in cfg['components']:
        a=c['alias'];assert c['peso_exacto']==WEIGHTS[a] and c['peso_efectivo']==float(Fraction(WEIGHTS[a])) and c['activo']
        assert list(c['features']) and not {'ID','RECARGA'}&set(c['features'])
        folder=ROOT/c['source_run'];t=load_json(folder/'manifiesto_entrenamiento.json')
        assert digest(folder/'configuraciones.json')==t['artifact_hashes']['configuraciones.json']
        original=load_json(folder/'configuraciones.json');s=original['specs'][c['source_column']]
        assert s['features']==c['features'] and s['families']==c['familias']
        p=s['parameters'] if 'parameters' in s else original['parameters_boosters'][c['modelo']]
        assert p==c['parametros']
        if a in ['N1','N2']:
            epochs=[int(f['selected_epochs']) for f in c['fold_artifacts']]
            fixed=56 if a=='N1' else 55
            assert int(np.median(epochs))==fixed==c['propuesta_reajuste_posterior']['epocas_fijas']
            assert c['propuesta_reajuste_posterior']['semilla']==20001
            assert p['architectures']['MLP_S']['hidden']==[64,32] and p['batch_size']==512 and p['learning_rate']==.001
    assert sum(Fraction(v) for v in WEIGHTS.values())==1
    meta=load_json(ROOT/'00_data/split_80_20/split_metadata.json')
    assert meta['roles']=={'train.csv':'training','test.csv':'local_evaluation','val.csv':'unlabeled_kaggle_test'}
    out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('EVAL_SUB004_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    SUB.mkdir();shutil.copy2(SOURCE_CONFIG,out/'configuracion_congelada.json');shutil.copy2(SOURCE_CONFIG,SUB/'configuracion_final.json')
    sha=digest(SOURCE_CONFIG)
    plan={'submission_id':'SUB_004','configuration':'W00300','configuration_sha256':sha,'frozen_at_utc':now(),
        'weights':WEIGHTS,'neural_epochs':{'N1':56,'N2':55},'neural_seed':20001,'budget':{'local':7,'final':7,'total':14},
        'versions':{name:version(name) for name in ['torch','numpy','pandas','scikit-learn','catboost','lightgbm','xgboost']},
        'python':sys.version,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'threads':4,'deterministic_pytorch':True,'AMP':False,'TF32':False,
        'expected_data_hashes':meta,'code_hashes':codes(),'bootstrap':{'replicates':500,'seed':428004,'confidence':.95,'min_per_class':30},
        'family_diagnostics':'Cuatro contrastes descriptivos: excluir una familia y renormalizar; no candidatas ni selección.',
        'holdout_rule':'Solo evaluación; continuar independientemente del AUC. Detener solo por error técnico/integridad/leakage.',
        'current_authorization':{'local_evaluation':True,'full_data_refit_after_local_documentation':True,'kaggle_submission':False},
        'epoch_policy_limit':'Medianas trasladadas a mayor muestra: heurística congelada, no optimalidad garantizada.',
        'independent_evaluation':False}
    save_json(out/'plan_congelado.json',plan)
    preserved={}
    for name in ['SUB_001','SUB_002','SUB_003']:preserved.update(snapshot(ROOT/'99_Submissions'/name))
    save_json(SUB/'manifiesto.json',{'submission_id':'SUB_004','status':'configuration_frozen','configuration_sha256':sha,
        'evaluation_run':rel(out),'plan_sha256':digest(out/'plan_congelado.json'),'configuration_frozen_at_utc':plan['frozen_at_utc'],
        'source_configuration':rel(SOURCE_CONFIG),'source_parent_manifest_sha256':digest(PARENT/'manifiesto.json'),
        'historical_preserved':preserved,'data_sources':{},'failures':[],
        'kaggle':{'status':'not_submitted','attempt_count':0,'authorized':False},'operational_baseline_changed':False})
    check_frozen();return out


def check_frozen():
    m=manifest();out=ROOT/m['evaluation_run'];sha=m['configuration_sha256']
    for p in [SOURCE_CONFIG,SUB/'configuracion_final.json',out/'configuracion_congelada.json']:assert digest(p)==sha,p
    assert digest(out/'plan_congelado.json')==m['plan_sha256']
    plan=load_json(out/'plan_congelado.json')
    for path,h in plan['code_hashes'].items():assert digest(ROOT/path)==h,path
    for name,v in plan['versions'].items():assert version(name)==v,name
    assert digest(PARENT/'manifiesto.json')==m['source_parent_manifest_sha256']
    return plan


def data_read(kind,name):
    plan=check_frozen();path=ROOT/'00_data'/kind/name
    expected=plan['expected_data_hashes']['outputs_sha256' if kind=='split_80_20' else 'sources_sha256'][name]
    assert digest(path)==expected,path
    m=manifest();m['data_sources'][rel(path)]=expected;save_json(SUB/'manifiesto.json',m)
    return pd.read_csv(path,float_precision='round_trip')


def assert_data(df,rows,labeled):
    assert len(df)==rows and df.ID.is_unique and df.ID.notna().all()
    assert list(df.drop(columns=['ID','RECARGA'] if labeled else ['ID']).columns)==list(ORIGINALS)
    if labeled:assert set(df.RECARGA)=={0,1} and df.RECARGA.notna().all()
    else:assert 'RECARGA' not in df


def receipt(folder,token):
    r=load_json(folder/'resultado.json');assert r['context_token']==token
    for name,h in r['artifact_hashes'].items():assert digest(folder/name)==h,folder/name
    return r


def fit_component(data,frame,c,folder,token,scope):
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'resultado.json').exists():return receipt(folder,token)
    start=perf_counter();parameters=deepcopy(c['parametros']);y=data.RECARGA.to_numpy();files=[];extra={};caught=[]
    if c['modelo']=='MLP_S':
        runtime=neural_runtime(parameters);seed_everything(20001)
        pipeline,x=runtime.preprocess_fit(frame.to_numpy(dtype=np.float64))
        architecture=parameters['architectures']['MLP_S'];model=runtime.MLP(len(frame.columns),**architecture).to('cuda')
        opt=torch.optim.AdamW(model.parameters(),lr=parameters['learning_rate'],weight_decay=parameters['weight_decay'])
        xt=torch.as_tensor(x,device='cuda');yt=torch.as_tensor(y,dtype=torch.float32,device='cuda')
        epochs=56 if c['alias']=='N1' else 55;history=[]
        for epoch in range(1,epochs+1):
            loss=runtime.epoch_fit(model,opt,xt,yt);history.append({'epoca':epoch,'loss_online_dropout':loss})
            if epoch==1 or epoch%20==0 or epoch==epochs:print(scope,c['alias'],'época',epoch,'/',epochs,flush=True)
        runtime.synchronize(torch.device('cuda'));fit_seconds=perf_counter()-start
        torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'features':c['features'],
            'architecture':architecture,'epoch':epochs,'seed':20001},folder/'modelo.pt')
        joblib.dump(pipeline,folder/'preprocesador.joblib');pd.DataFrame(history).to_csv(folder/'historial.csv',index=False)
        effective={'configuration':parameters,'epochs':epochs,'seed':20001,'device':'cuda','training_rows':len(data)}
        extra={'epocas':epochs,'semilla':20001,'loss_primera':history[0]['loss_online_dropout'],'loss_ultima':history[-1]['loss_online_dropout']}
        files=['modelo.pt','preprocesador.joblib','historial.csv'];device='cuda'
    else:
        p=deepcopy(parameters)
        if p.get('missing')=='nan':p['missing']=np.nan
        model={'CAT_07':CatBoostClassifier,'XGBP_06':XGBClassifier,'LGB_06':LGBMClassifier}[c['modelo']](**p)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(frame,y)
        if c['modelo']=='XGBP_06':torch.cuda.synchronize()
        fit_seconds=perf_counter()-start;joblib.dump(model,folder/'modelo.joblib');files=['modelo.joblib']
        if c['modelo']=='CAT_07':
            effective=model.get_all_params();device=effective['task_type'];assert device=='CPU' and model.tree_count_==p['iterations']
        elif c['modelo']=='XGBP_06':
            effective=json.loads(model.get_booster().save_config());device=effective['learner']['generic_param']['device']
            assert device.startswith('cuda') and model.get_booster().num_boosted_rounds()==p['n_estimators']
        else:effective=model.booster_.params;device=effective['device_type'];assert device=='cpu' and model.n_estimators_==p['n_estimators']
    save_json(folder/'parametros_solicitados.json',parameters);save_json(folder/'parametros_efectivos.json',effective)
    files+=['parametros_solicitados.json','parametros_efectivos.json']
    r={'context_token':token,'alias':c['alias'],'scope':scope,'training_rows':len(data),'training_ids_sha256':digest_ids(data.ID),
        'features':c['features'],'fresh_model':True,'fit_seconds':fit_seconds,'device':device,**extra,
        'warnings':[{'type':w.category.__name__,'message':str(w.message)} for w in caught],
        'artifact_hashes':{name:digest(folder/name) for name in files}}
    save_json(folder/'resultado.json',r);del model;gc.collect();torch.cuda.empty_cache()
    print(scope,c['alias'],'ajuste guardado',round(fit_seconds,2),'s',flush=True);return r


def digest_ids(ids):
    from hashlib import sha256
    return sha256(pd.util.hash_pandas_object(ids,index=False).to_numpy().tobytes()).hexdigest()


def train_scope(data,scope):
    assert torch.cuda.is_available(),'CUDA histórica requerida; no cambiar backend silenciosamente.'
    torch.set_num_threads(4);check_frozen();seed_everything(42)
    base=outdir() if scope=='local' else SUB
    token=manifest()['configuration_sha256']+':'+scope+':'+digest_ids(data.ID)
    matrices={};results=[]
    for c in configuration()['components']:
        k=tuple(c['familias'])
        if k not in matrices:matrices[k]=transform_features(data,FeatureConfig(k,c['f07_mode'] or 'add'))
        frame=matrices[k];assert list(frame.columns)==c['features'] and np.isfinite(frame.to_numpy(dtype=np.float64)).all()
        results.append(fit_component(data,frame,c,base/'modelos'/c['alias'],token,scope))
    assert len(results)==7
    return results


def predict_one(folder,c,frame):
    if c['modelo']=='MLP_S':return neural_runtime(c['parametros']).predict_saved(folder,frame,device=torch.device('cuda'))
    model=joblib.load(folder/'modelo.joblib')
    names=model.feature_names_ if c['modelo']=='CAT_07' else model.feature_names_in_
    assert list(names)==c['features'] and list(model.classes_)==[0,1]
    return np.asarray(model.predict_proba(frame)[:,1],dtype=np.float64)


def predictions(data,scope):
    base=outdir() if scope=='local' else SUB;path=base/'predicciones_componentes.csv'
    if path.exists():
        m=manifest();assert digest(path)==m[scope+'_prediction_sha256'];saved=pd.read_csv(path,float_precision='round_trip')
        np.testing.assert_array_equal(saved.ID,data.ID);return saved
    matrices={};saved=data[['ID']].copy();checks=[]
    for c in configuration()['components']:
        k=tuple(c['familias'])
        if k not in matrices:matrices[k]=transform_features(data,FeatureConfig(k,c['f07_mode'] or 'add'))
        frame=matrices[k];assert list(frame.columns)==c['features'];folder=base/'modelos'/c['alias']
        # Recargar y repetir inferencia con una segunda instancia persistida.
        start=perf_counter();p=predict_one(folder,c,frame);seconds=perf_counter()-start
        again=predict_one(folder,c,frame);atol=1e-7 if c['modelo']=='MLP_S' else 0
        np.testing.assert_allclose(p,again,atol=atol,rtol=0)
        assert p.shape==(len(data),) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        saved[c['alias']]=p;checks.append({'alias':c['alias'],'scope':scope,'prediction_seconds':seconds,
            'reload_max_difference':float(np.max(np.abs(p-again))),'atol':atol,'status':'PASS'})
    saved['W00300']=blend(saved);saved.to_csv(path,index=False,float_format='%.17g')
    pd.DataFrame(checks).to_csv(base/'metricas_recarga.csv',index=False)
    update(**{scope+'_prediction_sha256':digest(path)});return saved


def blend(frame):
    p=(frame.C1.to_numpy()+frame.C2.to_numpy()+frame.C3.to_numpy())/8
    p=p+frame.X1.to_numpy()/5+frame.L1.to_numpy()/5+9*(frame.N1.to_numpy()+frame.N2.to_numpy())/80
    direct=frame[list(WEIGHTS)].to_numpy(dtype=np.float64)@np.array([float(Fraction(w)) for w in WEIGHTS.values()])
    np.testing.assert_allclose(p,direct,atol=1e-15,rtol=0)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p


def evaluate_local():
    out=freeze();check_frozen()
    if (out/'evaluacion_completa.json').exists():
        marker=load_json(out/'evaluacion_completa.json')
        for name,h in marker['artifacts'].items():assert digest(out/name)==h,name
        return out
    train=data_read('split_80_20','train.csv');assert_data(train,117043,True)
    receipts=train_scope(train,'local')
    if not manifest().get('holdout_first_access_utc'):update(holdout_first_access_utc=now(),status='local_models_trained')
    holdout=data_read('split_80_20','test.csv');assert_data(holdout,29261,True)
    assert not set(train.ID)&set(holdout.ID)
    pred=predictions(holdout,'local')
    from diagnostico_final import evaluate
    evaluate(out,train,holdout,pred,receipts)
    assert (PHASE/'02_conclusiones_evaluacion.md').exists()
    shutil.copy2(PHASE/'02_conclusiones_evaluacion.md',out/'conclusiones_evaluacion_congeladas.md')
    marker={'status':'complete','documented_at_utc':now(),'conclusions_sha256':digest(out/'conclusiones_evaluacion_congeladas.md'),
        'artifacts':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file() and p.name!='evaluacion_completa.json'}}
    save_json(out/'evaluacion_completa.json',marker);update(status='local_evaluation_documented',holdout_evaluation_count=1)
    return out


def prepare_final():
    out=outdir();check_frozen();assert (out/'evaluacion_completa.json').exists()
    assert digest(out/'conclusiones_evaluacion_congeladas.md')==load_json(out/'evaluacion_completa.json')['conclusions_sha256']
    if manifest()['status']=='ready_to_submit':return verify_final()
    update(full_train_first_access_utc=manifest().get('full_train_first_access_utc') or now())
    train=data_read('split_80_20','train.csv');holdout=data_read('split_80_20','test.csv')
    full=data_read('raw','train.csv');official=data_read('raw','test.csv');val=data_read('split_80_20','val.csv')
    assert_data(full,146304,True);assert_data(official,62702,False);assert_data(val,62702,False)
    pd.testing.assert_frame_equal(pd.concat([train,holdout]).set_index('ID').sort_index(),full.set_index('ID').sort_index())
    pd.testing.assert_frame_equal(official,val);assert not set(full.ID)&set(official.ID)
    sample=data_read('raw','submission.csv');assert list(sample.columns)==['ID','RECARGA'] and len(sample)==62702
    np.testing.assert_array_equal(sample.ID,official.ID)
    control={'raw_train_is_development_union_holdout':True,'raw_test_equals_val_content_and_order':True,
        'training_test_disjoint_ids':True,'sample_order_matches_official':True}
    save_json(SUB/'controles_datos.json',control)
    train_scope(full,'final');pred=predictions(official,'final')
    submission=pd.DataFrame({'ID':official.ID,'RECARGA':pred.W00300})
    submission.to_csv(SUB/'submission.csv',index=False,float_format='%.17g')
    check_submission(official)
    from diagnostico_final import submission_readme
    submission_readme()
    update(status='ready_to_submit',submission_sha256=digest(SUB/'submission.csv'),submission_rows=62702,
        completed_fits={'local':7,'final':7,'total':14},prepared_at_utc=now(),
        artifacts={rel(p):digest(p) for root in [SUB,out] for p in root.rglob('*') if p.is_file() and p!=SUB/'manifiesto.json'})
    return verify_final()


def check_submission(official):
    frame=pd.read_csv(SUB/'submission.csv',float_precision='round_trip')
    assert list(frame.columns)==['ID','RECARGA'] and len(frame)==62702 and frame.ID.is_unique and frame.ID.notna().all()
    np.testing.assert_array_equal(frame.ID,official.ID)
    assert pd.api.types.is_numeric_dtype(frame.RECARGA) and np.isfinite(frame.RECARGA).all() and frame.RECARGA.between(0,1).all()
    pred=pd.read_csv(SUB/'predicciones_componentes.csv',float_precision='round_trip')
    np.testing.assert_array_equal(frame.ID,pred.ID);np.testing.assert_allclose(frame.RECARGA,blend(pred),atol=1e-15,rtol=0)
    return frame


def verify_final():
    m=manifest();check_frozen();assert m['status']=='ready_to_submit'
    for path,h in {**m['historical_preserved'],**m['data_sources'],**m['artifacts']}.items():assert digest(ROOT/path)==h,path
    official=data_read('raw','test.csv');frame=check_submission(official)
    results=[];matrices={}
    for c in configuration()['components']:
        k=tuple(c['familias'])
        if k not in matrices:matrices[k]=transform_features(official,FeatureConfig(k,c['f07_mode'] or 'add'))
        p=predict_one(SUB/'modelos'/c['alias'],c,matrices[k]);saved=pd.read_csv(SUB/'predicciones_componentes.csv',usecols=[c['alias']],float_precision='round_trip')[c['alias']].to_numpy()
        tolerance=1e-7 if c['modelo']=='MLP_S' else 0
        np.testing.assert_allclose(p,saved,atol=tolerance,rtol=0);results.append(float(np.max(np.abs(p-saved))))
    assert digest(SUB/'submission.csv')==m['submission_sha256']
    return {'status':'ready_to_submit','rows':len(frame),'submission_path':str((SUB/'submission.csv').resolve()),
        'sha256':m['submission_sha256'],'reloaded_components':7,'max_prediction_difference':max(results),
        'kaggle_submitted':False,'historical_submissions_preserved':True}
