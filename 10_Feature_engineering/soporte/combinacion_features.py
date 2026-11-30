"""Seis combinaciones autorizadas. Reutiliza selectores y folds del screening."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from screening_features import (ROOT, PHASE, MLP_CONFIG, read_context, tree_fold, neural_fold,
    validate_receipt, artifacts, index_hash, digest, load_json, save_json, relative, seed_everything, simple_metrics)
from feature_engineering import FeatureConfig, transform_features, feature_names
from blending_componentes import verify_run as verify_blending

SCREEN = PHASE/'00_resultados/FE_SCREEN_20261130_185545_376826'
BLEND = PHASE/'00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969'
GLOBAL = 'ENS_ORIGINAL_XGBP_06'
PROVISIONAL = 'BLEND_CAT_07_F06__MLP_S_F07'
MAXIMUM = PROVISIONAL+'_replace'
BEST = {'XGBP_06':'XGBP_06_F04','CAT_07':'CAT_07_F06','LGB_06':'LGB_06_F06','MLP_S':'MLP_S_F07'}
SPECS = [
    {'id':'XGBP_F04_F06','modelo_base':'XGBP_06','families':['F04','F06'],'n_features':23},
    {'id':'CAT_F04_F06','modelo_base':'CAT_07','families':['F04','F06'],'n_features':23},
    {'id':'LGB_F04_F06','modelo_base':'LGB_06','families':['F04','F06'],'n_features':23},
    {'id':'MLPS_F06_F07','modelo_base':'MLP_S','families':['F06','F07'],'n_features':25},
    {'id':'MLPS_F03_F07','modelo_base':'MLP_S','families':['F03','F07'],'n_features':28},
    {'id':'MLPS_F03_F06_F07','modelo_base':'MLP_S','families':['F03','F06','F07'],'n_features':33},
]


def code_hashes():
    return {relative(p):digest(p) for p in [Path(__file__),PHASE/'soporte/screening_features.py',
        PHASE/'soporte/feature_engineering.py',ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py']}


def read_inputs():
    data, assignment, folds, inner, original, _, parameters, sources = read_context()
    verify_blending(BLEND)  # Solo OOF; no carga modelos históricos.
    sm, sa = load_json(SCREEN/'manifiesto_entrenamiento.json'), load_json(SCREEN/'manifiesto_analisis.json')
    bm = load_json(BLEND/'manifiesto.json')
    assert sm['status']==sa['status']==bm['status']=='complete'
    assert digest(SCREEN/'manifiesto_entrenamiento.json')==sa['training_manifest_sha256']
    def read(folder, name, expected):
        p=folder/name; assert digest(p)==expected,name
        sources[relative(p)]=digest(p)
        return pd.read_csv(p,float_precision='round_trip')
    frozen=read(SCREEN,'predicciones_oof.csv',sm['artifact_hashes']['predicciones_oof.csv'])
    individual=read(SCREEN,'comparacion_general.csv',sa['artifact_hashes']['comparacion_general.csv'])
    individual_folds=read(SCREEN,'metricas_por_fold.csv',sa['artifact_hashes']['metricas_por_fold.csv'])
    blends=read(BLEND,'predicciones_oof.csv',bm['artifact_hashes']['predicciones_oof.csv'])
    ensemble_summary=read(BLEND,'comparacion_general.csv',bm['artifact_hashes']['comparacion_general.csv'])
    ensemble_folds=read(BLEND,'metricas_por_fold.csv',bm['artifact_hashes']['metricas_por_fold.csv'])
    history=read(SCREEN,'historiales_neuronales.csv',sa['artifact_hashes']['historiales_neuronales.csv'])
    for frame in [frozen,blends]:
        for col in ['ID','RECARGA','EDAD','ANTIG']:np.testing.assert_array_equal(frame[col],data[col])
        np.testing.assert_array_equal(frame.fold,assignment)
        np.testing.assert_array_equal(frame.row_index,np.arange(len(data)))
    for m,p in original.items():np.testing.assert_array_equal(frozen[m],p)
    for name,expected in [(GLOBAL,.9189879136863282),(PROVISIONAL,.919920716528),(MAXIMUM,.919920824148)]:
        assert np.isclose(ensemble_summary.set_index('id').loc[name,'auc_cv_media'],expected,atol=1e-12,rtol=0)
    expected_individual={'XGBP_06_F04':.919644163291,'CAT_07_F06':.919749611199,
                         'LGB_06_F06':.919377090023,'MLP_S_F07':.916857804393}
    for name,expected in expected_individual.items():
        assert np.isclose(individual.set_index('id').loc[name,'auc_cv_media'],expected,atol=1e-12,rtol=0)
    for p in [SCREEN/'manifiesto_entrenamiento.json',SCREEN/'manifiesto_analisis.json',BLEND/'manifiesto.json']:
        sources[relative(p)]=digest(p)
    data=data.copy();data['fold']=assignment  # Metadato de evaluación; transform_features lo excluye.
    return data,assignment,folds,inner,parameters,sources,frozen,individual,individual_folds,blends,ensemble_summary,ensemble_folds,history


def train(out=None):
    from time import perf_counter
    started=perf_counter()
    data,assignment,folds,inner,params,sources,*_=read_inputs()
    assert torch.cuda.is_available(),'CUDA histórica no disponible; no cambiar backend silenciosamente.'
    torch.set_num_threads(4);seed_everything(42);device=torch.device('cuda')
    schemas={}
    for s in SPECS:
        names=feature_names(FeatureConfig(tuple(s['families']),'add'))
        assert len(names)==s['n_features'] and not {'ID','RECARGA','fold'}&set(names)
        schemas[s['id']]={**s,'familia':'+'.join(s['families']),'modo':'add','features':names}
    config={'specs':schemas,'parameters_boosters':params,'parameters_mlp':MLP_CONFIG,
            'backends':{'XGBP_06':'cuda','CAT_07':'CPU','LGB_06':'cpu','MLP_S':'cuda'},
            'budget':{'booster_external':15,'neural_selection':15,'neural_refit':15,'new_ensembles':33},
            'weights':{'booster':.85,'MLP':.15},'primary_reference':PROVISIONAL,
            'practical_auc_delta':.00005,'interaction_tolerance':.00001,
            'source_train_sha256':sources['00_data/split_80_20/train.csv']}
    codes=code_hashes()
    token=sha256(json.dumps({'config':config,'sources':sources,'code':codes},sort_keys=True).encode()).hexdigest()
    if out is None:
        out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('FE_COMBINACION_%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True)
        save_json(out/'configuraciones.json',config)
        save_json(out/'manifiesto_entrenamiento.json',{'status':'running','context_token':token,'sources':sources,
            'code_hashes':codes,'created_at_utc':datetime.now(timezone.utc).isoformat(),'rows':len(data),
            'new_configurations':6,'expected_external_fits':30,'expected_neural_selection_fits':15,
            'holdout_used':False,'kaggle_test_used':False,'original_full_train_used':False,
            'baseline_retrained':False,'submission_performed':False,
            'versions':{n:version(n) for n in ['torch','numpy','pandas','xgboost','catboost','lightgbm','scikit-learn']},
            'gpu':torch.cuda.get_device_name(0),'threads':4})
        arrays={f'fold_{f}_{key}':ix for f,(a,b) in enumerate(folds,1) for key,ix in [('fit',a),('validation',b)]}
        arrays.update({f'fold_{f}_inner_{key}':ix for f,(a,b) in inner.items() for key,ix in [('fit',a),('validation',b)]})
        np.savez_compressed(out/'particiones.npz',**arrays)
    else:
        out=Path(out)
        assert load_json(out/'manifiesto_entrenamiento.json')['context_token']==token
        assert load_json(out/'configuraciones.json')==config
    print('EJECUCION',out.name,flush=True)
    oof=data[['ID','RECARGA','EDAD','ANTIG']].copy();oof.insert(0,'row_index',np.arange(len(data)));oof['fold']=assignment
    for s in SPECS:
        spec=schemas[s['id']];frame=transform_features(data,FeatureConfig(tuple(s['families']),'add'))
        assert list(frame.columns)==spec['features'] and frame.shape==(117043,s['n_features'])
        values=frame.to_numpy(dtype=np.float64) if s['modelo_base']=='MLP_S' else frame
        p=np.full(len(data),np.nan)
        for f,(fit,valid) in enumerate(folds,1):
            folder=out/'modelos'/s['id']/f'fold_{f}';folder.mkdir(parents=True,exist_ok=True)
            if (folder/'resultado.json').exists():
                r=validate_receipt(folder,'resultado.json',token);z=np.load(folder/'predicciones.npz')
                for col,expected in [('row_index',valid),('ID',data.ID.iloc[valid]),('RECARGA',data.RECARGA.iloc[valid]),('fold',np.full(len(valid),f))]:
                    np.testing.assert_array_equal(z[col],expected)
                pv=z['probabilidad'];print(s['id'],'fold',f,'recuperado',flush=True)
            else:
                if s['modelo_base']=='MLP_S':
                    pv,stats,files=neural_fold(spec,f,values,data.RECARGA,fit,valid,inner[f],out,folder,device,token)
                else:pv,stats,files=tree_fold(spec,f,values,data.RECARGA,fit,valid,params[s['modelo_base']],folder)
                metrics=simple_metrics(data.RECARGA.iloc[valid].to_numpy(),pv)
                row={**s,'fold':f,'n_ajuste':len(fit),'n_validacion':len(valid),'n_predictores':frame.shape[1],
                    'auc_validacion':metrics['roc_auc'],'log_loss':metrics['log_loss'],'brier_score':metrics['brier_score'],**stats}
                row['brecha_auc']=row['auc_ajuste']-row['auc_validacion']
                np.savez_compressed(folder/'predicciones.npz',row_index=valid,ID=data.ID.iloc[valid].to_numpy(),
                    RECARGA=data.RECARGA.iloc[valid].to_numpy(),fold=np.full(len(valid),f),probabilidad=pv)
                r={'context_token':token,'fit_index_sha256':index_hash(fit),'valid_index_sha256':index_hash(valid),
                   'metrics':row,'artifact_hashes':artifacts(folder,files+['predicciones.npz'])}
                save_json(folder/'resultado.json',r)
                print(s['id'],'fold',f,f"AUC={row['auc_validacion']:.9f}",flush=True)
            assert r['fit_index_sha256']==index_hash(fit) and r['valid_index_sha256']==index_hash(valid)
            p[valid]=pv;gc.collect();torch.cuda.empty_cache()
        assert np.isfinite(p).all();oof[s['id']]=p
        oof.to_csv(out/'predicciones_oof.csv',index=False,float_format='%.17g')
    for name,expected in sources.items():assert digest(ROOT/name)==expected,name
    receipts=list((out/'modelos').glob('*/fold_*/resultado.json'));assert len(receipts)==30
    m=load_json(out/'manifiesto_entrenamiento.json')
    m.update(status='complete',verified_external_fits=30,verified_neural_selection_fits=15,
             invocation_seconds=perf_counter()-started,completed_at_utc=datetime.now(timezone.utc).isoformat())
    m['artifact_hashes']={p.relative_to(out).as_posix():digest(p) for p in [*receipts,out/'configuraciones.json',out/'particiones.npz',out/'predicciones_oof.csv']}
    save_json(out/'manifiesto_entrenamiento.json',m)
    return out


def get_or_run(run_id=None,new=False):
    from analisis_combinacion_features import analyze,verify
    if run_id:
        out=PHASE/'00_resultados'/run_id
        assert out.resolve().parent==(PHASE/'00_resultados').resolve()
    else:
        previous=sorted((PHASE/'00_resultados').glob('FE_COMBINACION_*/manifiesto_entrenamiento.json'))
        out=previous[-1].parent if previous and not new else None
    if out is None or load_json(out/'manifiesto_entrenamiento.json')['status']!='complete':out=train(out)
    if not (out/'manifiesto_analisis.json').exists():analyze(out)
    verify(out,reload_models=not (out/'metricas_reproduccion.csv').exists())
    return out
