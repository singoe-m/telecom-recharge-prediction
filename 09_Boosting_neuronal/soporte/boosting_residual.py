"""Boosting neuronal con offsets anidados: ningún fold externo participa en sus ajustes."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import argparse
import json
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
from xgboost import XGBClassifier, build_info

ROOT=Path(__file__).resolve().parents[2]
PHASE=ROOT/'09_Boosting_neuronal'
sys.path.insert(0,str(ROOT/'08_Benchmark_MLP/soporte'))
from benchmark_mlp import MLP, read_sources, seed_everything, preprocess_fit, transform, digest, save_json, load_json, synchronize
from aporte_mlp_s import read_frozen, simple_metrics

CONFIG={
    'architectures':{
        'RES_MLP_S':{'hidden':[64,32],'dropout':.10,'include_logit':False},
        'RES_MLP_M':{'hidden':[128,64,32],'dropout':.15,'include_logit':False},
        'RES_MLP_S_LOGIT':{'hidden':[64,32],'dropout':.10,'include_logit':True}},
    'eta_train':1.,'eta_evaluation':[0.,.25,.50,.75,1.],
    'optimizer':'AdamW','learning_rate':.001,'weight_decay':.0001,'batch_size':512,
    'max_epochs':150,'patience':15,'epoch_selection':'min validation BCE, including zero-initialized epoch 0',
    'internal_crossfit_folds':3,'outer_cf_seed_base':9000,'selector_cf_seed_base':19000,
    'selector_split':'same 80/20 internal stratified indices as phase08 (4200 + outer fold)',
    'selection_seed_base':10000,'refit_seed_base':20000,
    'preprocessing':'median + StandardScaler fit only on eligible training; logit standardized only for LOGIT input',
    'offset':'raw XGBoost margin, detached; base estimator frozen during neural training',
    'output_head_initialization':'weights=0, bias=0; correction can have either sign',
    'precision':'float32 neural training; float64 sigmoid and probability metrics',
    'inference_batch_size':8192,'deterministic_algorithms':True,
    'base_probability_reproduction_atol':1e-7,'hybrid_reload_atol':1e-7,
    'max_sigmoid_roundoff_atol':2e-7,'historical_configuration_selection_reused':True,
    'scope':'nested training and early stopping for this phase; not independent of prior research selection',
}


def rel(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def index_hash(index):
    from hashlib import sha256
    return sha256(np.asarray(index,dtype='<i8').tobytes()).hexdigest()


def model_name(architecture,eta):
    return f'{architecture}_eta_{round(eta*100):03d}'


def load_data():
    data,features,assignment,folds,inner,_,_,sources,_=read_sources()
    frozen,extra=read_frozen();sources.update(extra)
    for column in ['ID','RECARGA','EDAD','ANTIG']:
        np.testing.assert_array_equal(data[column],frozen[column])
    np.testing.assert_array_equal(assignment,frozen.fold)
    directory=ROOT/'08_Benchmark_MLP/00_resultados/PESOS_MLPS_20261130_144052_952531'
    manifest=load_json(directory/'manifiesto.json')
    for filename in ['predicciones_oof_finalistas.csv','comparacion_general.csv']:
        assert digest(directory/filename)==manifest['artifact_hashes'][filename]
        sources[rel(directory/filename)]=digest(directory/filename)
    horizontal=pd.read_csv(directory/'predicciones_oof_finalistas.csv',float_precision='round_trip')
    for column in ['ID','RECARGA','fold']:
        np.testing.assert_array_equal(horizontal[column],frozen[column])
    references={'XGBP_06_historico':frozen.XGBP_06.to_numpy(),
                'MLP_S':frozen.MLP_S.to_numpy(),
                'HORIZONTAL_85_15':horizontal.XGBP_MLPS_015pct.to_numpy()}
    expected={'XGBP_06_historico':.9187227412638761,'MLP_S':.9133151170640634,'HORIZONTAL_85_15':.9189879136863282}
    for label,p in references.items():
        auc=np.mean([roc_auc_score(data.RECARGA.iloc[v],p[v]) for _,v in folds])
        assert np.isclose(auc,expected[label],atol=1e-12,rtol=0),(label,auc)
    selection_path=ROOT/'07_Optimizacion_de_modelos/00_resultados/TUNE_XGBP_20261124_233009_832989/seleccion.json'
    selection=load_json(selection_path)
    assert selection['selected_configuration']=='XGBP_06' and selection['features']==features
    sources[rel(selection_path)]=digest(selection_path)
    return data,features,assignment,folds,inner,references,sources,selection['selected_parameters']


class ResidualMLP(MLP):
    def __init__(self,n_features,hidden,dropout):
        super().__init__(n_features,hidden,dropout)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)


def inputs(x,margin,include_logit):
    return np.column_stack([x,np.asarray(margin,dtype=np.float64)]) if include_logit else x


def probabilities(base_p,margin,correction,eta):
    delta=eta*np.asarray(correction,dtype=np.float64)
    result=expit(np.asarray(margin,dtype=np.float64)+delta)
    # Preserva la identidad exacta del booster cuando la corrección es cero.
    return np.where(delta==0,np.asarray(base_p,dtype=np.float64),result)


def booster_predict(model,frame):
    assert np.array_equal(model.classes_,[0,1])
    p=model.predict_proba(frame)[:,1].astype(np.float64)
    margin=model.predict(frame,output_margin=True).astype(np.float64)
    assert np.isfinite(margin).all() and np.isfinite(p).all()
    discrepancy=float(np.max(np.abs(expit(margin)-p)))
    assert discrepancy<=CONFIG['max_sigmoid_roundoff_atol'],discrepancy
    return p,margin,discrepancy


def fit_booster(data,features,fit,valid,out,key,outer_fold,stage,parameters,partitions,provenance,notices):
    start=perf_counter()
    assert not np.intersect1d(fit,valid).size
    partitions[key+'_train']=fit;partitions[key+'_valid']=valid
    model=XGBClassifier(**parameters)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.fit(data[features].iloc[fit],data.RECARGA.iloc[fit])
        fit_seconds=perf_counter()-start
        p,margin,error=booster_predict(model,data[features].iloc[valid])
    notices.extend({'scope':key,'type':w.category.__name__,'message':str(w.message)} for w in caught)
    path=out/'boosters'/f'{key}.joblib';joblib.dump(model,path)
    provenance.append({'modelo':key,'outer_fold':outer_fold,'etapa':stage,'n_train':len(fit),'n_valid':len(valid),
        'train_index_key':key+'_train','valid_index_key':key+'_valid','train_index_sha256':index_hash(fit),
        'valid_index_sha256':index_hash(valid),'modelo_path':path.relative_to(out).as_posix(),
        'modelo_sha256':digest(path),'segundos_ajuste':fit_seconds,'segundos_total':perf_counter()-start,
        'max_sigmoid_roundoff':error,'random_state':parameters['random_state']})
    pd.DataFrame(provenance).to_csv(out/'metricas_procedencia_boosters.csv',index=False)
    print(f'BASE {key}: train={len(fit)} valid={len(valid)} fit={fit_seconds:.2f}s',flush=True)
    return p,margin


def prepare_offsets(data,features,T,V,A,B,fold,parameters,out,partitions,provenance,notices):
    assert not np.intersect1d(T,V).size and set(A)|set(B)==set(T) and not np.intersect1d(A,B).size
    partitions[f'outer_{fold}_train']=T;partitions[f'outer_{fold}_valid']=V
    partitions[f'outer_{fold}_selector_train']=A;partitions[f'outer_{fold}_selector_valid']=B
    pV,mV=fit_booster(data,features,T,V,out,f'outer_{fold}_final',fold,'outer_final',parameters,partitions,provenance,notices)
    def crossfit(index,stage,seed):
        margins=np.full(len(index),np.nan);probability=np.full(len(index),np.nan);coverage=np.zeros(len(index),dtype=int)
        cv=StratifiedKFold(3,shuffle=True,random_state=seed)
        for inner,(train_local,val_local) in enumerate(cv.split(np.zeros(len(index)),data.RECARGA.iloc[index]),1):
            fit,valid=index[train_local],index[val_local]
            assert not np.intersect1d(fit,V).size
            if stage=='selector_cf':assert not np.intersect1d(fit,B).size
            p,m=fit_booster(data,features,fit,valid,out,f'outer_{fold}_{stage}_{inner}',fold,stage,parameters,partitions,provenance,notices)
            margins[val_local]=m;probability[val_local]=p;coverage[val_local]+=1
        assert (coverage==1).all() and np.isfinite(margins).all()
        return probability,margins
    pT,mT=crossfit(T,'outer_cf',CONFIG['outer_cf_seed_base']+fold)
    # Selección de épocas aislada también del nivel booster: ningún ajuste usa B.
    pB,mB=fit_booster(data,features,A,B,out,f'outer_{fold}_selector_base',fold,'selector_base',parameters,partitions,provenance,notices)
    pA,mA=crossfit(A,'selector_cf',CONFIG['selector_cf_seed_base']+fold)
    result={'T':T,'V':V,'A':A,'B':B,'pT':pT,'mT':mT,'pV':pV,'mV':mV,'pA':pA,'mA':mA,'pB':pB,'mB':mB}
    np.savez_compressed(out/f'offsets_outer_{fold}.npz',**result)
    return result


@torch.no_grad()
def residual_predictions(model,x):
    model.eval()
    result=torch.cat([model(x[i:i+CONFIG['inference_batch_size']]) for i in range(0,len(x),CONFIG['inference_batch_size'])])
    assert torch.isfinite(result).all().item()
    return result


def residual_epoch(model,optimizer,x,margin,y,loss_function):
    model.train();order=torch.randperm(len(x),device=x.device);loss_sum=torch.zeros((),device=x.device)
    for start in range(0,len(x),CONFIG['batch_size']):
        index=order[start:start+CONFIG['batch_size']]
        optimizer.zero_grad(set_to_none=True)
        combined=margin[index]+CONFIG['eta_train']*model(x[index])
        loss=loss_function(combined,y[index]);loss.backward();optimizer.step()
        loss_sum+=loss.detach()*len(index)
    value=float((loss_sum/len(x)).item())
    if not np.isfinite(value):raise FloatingPointError('Pérdida residual no finita; se detiene la ejecución.')
    return value


def train_selection(architecture,spec,x,y,offsets,fold,folder,device):
    start=perf_counter();A,B=offsets['A'],offsets['B']
    rawA=inputs(x[A],offsets['mA'],spec['include_logit']);rawB=inputs(x[B],offsets['mB'],spec['include_logit'])
    pipeline,a=preprocess_fit(rawA);b=transform(pipeline,rawB)
    seed=CONFIG['selection_seed_base']+fold;seed_everything(seed)
    model=ResidualMLP(a.shape[1],spec['hidden'],spec['dropout']).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    loss_function=nn.BCEWithLogitsLoss()
    xa,xb=torch.as_tensor(a,device=device),torch.as_tensor(b,device=device)
    ma,mb=torch.as_tensor(offsets['mA'],dtype=torch.float32,device=device),torch.as_tensor(offsets['mB'],dtype=torch.float32,device=device)
    ya,yb=torch.as_tensor(y[A],dtype=torch.float32,device=device),torch.as_tensor(y[B],dtype=torch.float32,device=device)
    assert not ma.requires_grad and not mb.requires_grad
    initial=residual_predictions(model,xb);assert torch.count_nonzero(initial).item()==0
    best=float(loss_function(mb,yb).item());best_epoch=0;stale=0
    state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    history=[{'modelo':architecture,'fold':fold,'etapa':'seleccion_interna','epoca':0,
        'loss_ajuste_eval':float(loss_function(ma,ya).item()),'loss_validacion_interna':best,
        'loss_online':np.nan,'auc_validacion_interna':float(roc_auc_score(y[B],offsets['pB']))}]
    for epoch in range(1,CONFIG['max_epochs']+1):
        online=residual_epoch(model,opt,xa,ma,ya,loss_function)
        ra,rb=residual_predictions(model,xa),residual_predictions(model,xb)
        loss_fit=float(loss_function(ma+ra,ya).item());loss_valid=float(loss_function(mb+rb,yb).item())
        if not np.isfinite([loss_fit,loss_valid]).all():raise FloatingPointError('BCE interna no finita.')
        p=probabilities(offsets['pB'],offsets['mB'],rb.cpu().numpy().astype(np.float64),1.)
        history.append({'modelo':architecture,'fold':fold,'etapa':'seleccion_interna','epoca':epoch,
            'loss_ajuste_eval':loss_fit,'loss_validacion_interna':loss_valid,'loss_online':online,
            'auc_validacion_interna':float(roc_auc_score(y[B],p))})
        if loss_valid<best:
            best,best_epoch,stale=loss_valid,epoch,0
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        if epoch==1 or epoch%10==0 or stale>=CONFIG['patience']:
            print(f'{architecture} fold={fold} selection epoch={epoch} BCE={loss_valid:.6f} best={best_epoch}',flush=True)
        if stale>=CONFIG['patience']:break
    folder.mkdir(parents=True)
    joblib.dump(pipeline,folder/'preprocesador_interno.joblib')
    torch.save({'state_dict':state,'input_dim':a.shape[1],'spec':spec,'epoch':best_epoch,'seed':seed},folder/'seleccion_interna.pt')
    synchronize(device)
    return best_epoch,len(history)-1,history,perf_counter()-start


def train_refit(architecture,spec,epochs,x,y,offsets,fold,features,folder,device):
    start=perf_counter();T,V=offsets['T'],offsets['V']
    raw=inputs(x[T],offsets['mT'],spec['include_logit']);pipeline,a=preprocess_fit(raw)
    seed=CONFIG['refit_seed_base']+fold;seed_everything(seed)
    model=ResidualMLP(a.shape[1],spec['hidden'],spec['dropout']).to(device)
    xa=torch.as_tensor(a,device=device);ya=torch.as_tensor(y[T],dtype=torch.float32,device=device)
    margin=torch.as_tensor(offsets['mT'],dtype=torch.float32,device=device)
    initial=residual_predictions(model,xa);assert torch.count_nonzero(initial).item()==0
    opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    loss_function=nn.BCEWithLogitsLoss();history=[]
    for epoch in range(1,epochs+1):
        loss=residual_epoch(model,opt,xa,margin,ya,loss_function)
        history.append({'modelo':architecture,'fold':fold,'etapa':'reajuste_externo','epoca':epoch,'loss_online':loss})
    synchronize(device);seconds=perf_counter()-start;prediction_start=perf_counter()
    v=transform(pipeline,inputs(x[V],offsets['mV'],spec['include_logit']))
    correction=residual_predictions(model,torch.as_tensor(v,device=device)).cpu().numpy().astype(np.float64)
    joblib.dump(pipeline,folder/'preprocesador.joblib')
    torch.save({'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'spec':spec,'input_dim':a.shape[1],
        'features':features,'fold':fold,'epoch':epochs,'seed':seed,'eta_train':1.,
        'booster_path':f'boosters/outer_{fold}_final.joblib'},folder/'modelo.pt')
    synchronize(device)
    return correction,history,seconds,perf_counter()-prediction_start


def predict_hybrid(out,architecture,fold,frame,etas=None,device=None):
    """Inferencia del sistema persistido de un fold, sin ajustar booster o red."""
    out=Path(out);folder=out/'modelos'/architecture/f'fold_{fold}'
    checkpoint=torch.load(folder/'modelo.pt',map_location='cpu',weights_only=True)
    booster=joblib.load(out/checkpoint['booster_path'])
    base_p,margin,_=booster_predict(booster,frame[checkpoint['features']])
    x=frame[checkpoint['features']].to_numpy(dtype=np.float64)
    pipeline=joblib.load(folder/'preprocesador.joblib')
    values=transform(pipeline,inputs(x,margin,checkpoint['spec']['include_logit']))
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    seed_everything(42)
    model=ResidualMLP(checkpoint['input_dim'],checkpoint['spec']['hidden'],checkpoint['spec']['dropout']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    correction=residual_predictions(model,torch.as_tensor(values,device=device)).cpu().numpy().astype(np.float64)
    return {eta:probabilities(base_p,margin,correction,eta) for eta in (etas or CONFIG['eta_evaluation'])}


def run_experiment():
    started=perf_counter()
    data,features,assignment,folds,selector,references,sources,base_parameters=load_data()
    run_id=datetime.now(timezone.utc).strftime('RES_%Y%m%d_%H%M%S_%f')
    out=PHASE/'00_resultados'/run_id;out.mkdir(parents=True,exist_ok=False);(out/'boosters').mkdir()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(min(4,os.cpu_count() or 1));seed_everything(42)
    parameters={k:v for k,v in base_parameters.items() if v is not None}
    parameters['missing']=np.nan
    if device.type=='cpu':parameters['device']='cpu'
    elif not build_info()['USE_CUDA']:raise RuntimeError('XGBoost sin CUDA; revisar dispositivo antes de ajustar modelos.')
    configuration={**CONFIG,'features':features,'base_parameters_recorded':base_parameters,'base_device_effective':parameters['device']}
    save_json(out/'configuracion.json',configuration)
    x,y=data[features].to_numpy(dtype=np.float64),data.RECARGA.to_numpy(dtype=int)
    result=data[['ID','RECARGA','EDAD','ANTIG']].copy();result.insert(0,'row_index',np.arange(len(data)));result['fold']=assignment
    for label,p in references.items():result[label]=p
    result['XGBP_06']=np.nan;corrections=result[['row_index','ID','RECARGA','EDAD','ANTIG','fold']].copy()
    corrections['logit_base']=np.nan
    for architecture in CONFIG['architectures']:
        corrections[architecture]=np.nan
        for eta in CONFIG['eta_evaluation']:result[model_name(architecture,eta)]=np.nan
    provenance,partitions,notices,training,history,reload_records,offset_stats=[],{},[],[],[],[],[]
    for fold,(T,V) in enumerate(folds,1):
        A,B=selector[fold];base_start=perf_counter()
        offsets=prepare_offsets(data,features,T,V,A,B,fold,parameters,out,partitions,provenance,notices)
        np.testing.assert_allclose(offsets['pV'],references['XGBP_06_historico'][V],atol=CONFIG['base_probability_reproduction_atol'],rtol=0)
        base_error=float(np.max(np.abs(offsets['pV']-references['XGBP_06_historico'][V])))
        result.loc[V,'XGBP_06']=offsets['pV'];corrections.loc[V,'logit_base']=offsets['mV']
        shared_seconds=perf_counter()-base_start
        for label,pkey,mkey,ix in [('selector_train_cf','pA','mA',A),('selector_validation_full_A','pB','mB',B),
                                  ('outer_train_cf','pT','mT',T),('outer_validation_full_T','pV','mV',V)]:
            margins=offsets[mkey];metrics=simple_metrics(y[ix],offsets[pkey])
            offset_stats.append({'fold':fold,'scope':label,'n':len(ix),'logit_mean':float(np.mean(margins)),
                'logit_std':float(np.std(margins)),'logit_p01':float(np.quantile(margins,.01)),
                'logit_p50':float(np.median(margins)),'logit_p99':float(np.quantile(margins,.99)),**metrics})
        np.savez_compressed(out/'particiones.npz',**partitions)
        pd.DataFrame(offset_stats).to_csv(out/'metricas_distribucion_offsets.csv',index=False)
        for architecture,spec in CONFIG['architectures'].items():
            fold_started=perf_counter();folder=out/'modelos'/architecture/f'fold_{fold}'
            epochs,ran,h,selection_seconds=train_selection(architecture,spec,x,y,offsets,fold,folder,device);history.extend(h)
            correction,h,refit_seconds,prediction_seconds=train_refit(architecture,spec,epochs,x,y,offsets,fold,features,folder,device);history.extend(h)
            corrections.loc[V,architecture]=correction
            reload=predict_hybrid(out,architecture,fold,data.iloc[V],device=device)
            maximum=0.
            for eta in CONFIG['eta_evaluation']:
                probability=probabilities(offsets['pV'],offsets['mV'],correction,eta)
                result.loc[V,model_name(architecture,eta)]=probability
                error=float(np.max(np.abs(reload[eta]-probability)));maximum=max(maximum,error)
                np.testing.assert_allclose(reload[eta],probability,atol=CONFIG['hybrid_reload_atol'],rtol=0)
                reload_records.append({'modelo':architecture,'fold':fold,'eta':eta,'n':len(V),'max_abs_difference':error})
            training.append({'modelo':architecture,'fold':fold,'n_train_outer':len(T),'n_valid_outer':len(V),
                'n_selector_train':len(A),'n_selector_valid':len(B),'input_dim':len(features)+int(spec['include_logit']),
                'epocas_seleccionadas':epochs,'epocas_seleccion_ejecutadas':ran,'eta_train':1.,
                'seed_selector_split':4200+fold,'seed_selection':10000+fold,'seed_refit':20000+fold,
                'seed_outer_crossfit':9000+fold,'seed_selector_crossfit':19000+fold,
                'segundos_seleccion':selection_seconds,'segundos_reajuste':refit_seconds,
                'segundos_prediccion':prediction_seconds,'segundos_total':perf_counter()-fold_started,
                'segundos_boosters_compartidos':shared_seconds,'max_reload_difference':maximum,
                'max_base_historical_difference':base_error})
            pd.DataFrame(training).to_csv(out/'metricas_entrenamiento.csv',index=False)
            pd.DataFrame(history).to_csv(out/'historiales_entrenamiento.csv',index=False)
            pd.DataFrame(reload_records).to_csv(out/'metricas_reproduccion.csv',index=False)
            print(f'NEURAL {architecture} fold={fold} epochs={epochs} seconds={training[-1]["segundos_total"]:.2f}',flush=True)
            if device.type=='cuda':torch.cuda.empty_cache()
        result.to_csv(out/'predicciones_oof.csv',index=False,float_format='%.17g')
        corrections.to_csv(out/'correcciones_oof.csv',index=False,float_format='%.17g')
    assert len(training)==15 and len(provenance)==40 and result.notna().all().all()
    assert all(digest(ROOT/p)==h for p,h in sources.items())
    manifest={'run_id':run_id,'created_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(data),
        'features':features,'sources':sources,'neural_selection_fits':15,'neural_outer_refits':15,'booster_fits':40,
        'offsets_shared_between_architectures':True,'global_historical_oof_used_for_residual_training':False,
        'holdout_used':False,'kaggle_test_used':False,'submission_performed':False,'eta_selection_exploratory':True,
        'historical_base_hyperparameter_selection_reused':True,'nested_new_training_and_epoch_selection':True,
        'environment':{'python':sys.version.split()[0],'device':str(device),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,
            'torch_cuda_runtime':torch.version.cuda,'threads':torch.get_num_threads(),
            'versions':{p:version(p) for p in ['torch','xgboost','numpy','pandas','scikit-learn','joblib','scipy']}},
        'warnings':notices,'training_seconds_total':perf_counter()-started,
        'code_hashes':{rel(p):digest(p) for p in (PHASE/'soporte').glob('*.py')},
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}}
    save_json(out/'manifiesto_entrenamiento.json',manifest)
    print('TRAINING_COMPLETE',out,flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--ejecutar',action='store_true');args=parser.parse_args()
    if args.ejecutar:run_experiment()
    else:parser.error('Se requiere --ejecutar para entrenar.')
