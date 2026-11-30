"""Screening acotado con persistencia por fold/selector; sin acceso a datos reservados."""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
import gc
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier, build_info
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

from feature_engineering import FAMILIES, FeatureConfig, transform_features, feature_names
from diagnostico_features import verify_run

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / '10_Feature_engineering'
sys.path.insert(0, str(ROOT / '08_Benchmark_MLP/soporte'))
from benchmark_mlp import (CONFIG as MLP_CONFIG, TREE_RUNS, read_sources, fit_selection, fit_refit,
                           predict_saved, digest, load_json, save_json, relative, seed_everything)
from aporte_mlp_s import read_frozen, simple_metrics

MODELS = ['XGBP_06', 'CAT_07', 'LGB_06', 'MLP_S']
DESIGN = PHASE / '00_resultados/FE_DISENO_20261130_182802_035968'


def specifications():
    result = [{'id': f'{model}_{family}', 'modelo_base': model, 'familia': family, 'modo': 'add'}
              for model in MODELS for family in FAMILIES]
    result.append({'id': 'MLP_S_F07_replace', 'modelo_base': 'MLP_S', 'familia': 'F07', 'modo': 'replace'})
    assert len(result) == 29 and len({s['id'] for s in result}) == 29
    return result


def read_context():
    verify_run(DESIGN)
    data, features, assignment, folds, inner, tree_oof, tree_metrics, sources, metadata = read_sources()
    frozen, extra = read_frozen(); sources.update(extra)
    for col in ['ID', 'RECARGA', 'EDAD', 'ANTIG']:
        np.testing.assert_array_equal(data[col], frozen[col])
    np.testing.assert_array_equal(assignment, frozen.fold)
    internal_path = ROOT / '08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466/indices_internos.npz'
    archived = np.load(internal_path)
    sources[relative(internal_path)] = digest(internal_path)
    for f in range(1, 6):
        a, b = archived[f'fold_{f}_fit'], archived[f'fold_{f}_validation']
        np.testing.assert_array_equal(a, inner[f][0]); np.testing.assert_array_equal(b, inner[f][1])
        inner[f] = (a, b)
    parent = ROOT / '08_Benchmark_MLP/00_resultados/MLP_20261130_025939_587466'
    mlp_config = load_json(parent / 'configuracion.json')
    assert mlp_config == MLP_CONFIG
    sources[relative(parent/'configuracion.json')] = digest(parent/'configuracion.json')
    sources[relative(parent/'historiales_entrenamiento.csv')] = digest(parent/'historiales_entrenamiento.csv')
    metrics = pd.read_csv(parent/'metricas_mlp_por_fold.csv')
    sources[relative(parent/'metricas_mlp_por_fold.csv')] = digest(parent/'metricas_mlp_por_fold.csv')
    sources[relative(DESIGN/'manifiesto.json')] = digest(DESIGN/'manifiesto.json')
    baselines = {m: frozen[m].to_numpy(dtype=np.float64) for m in MODELS}
    for model in MODELS[:-1]:
        np.testing.assert_array_equal(baselines[model], tree_oof[model])
    historical = pd.concat([tree_metrics.loc[tree_metrics.modelo.isin(MODELS)],
                            metrics.loc[metrics.modelo.eq('MLP_S')]], ignore_index=True)
    expected = dict(zip(MODELS, [.9187227412638761, .9185594855096271, .9183614435095346, .9133151170640634]))
    for m, p in baselines.items():
        auc = np.mean([roc_auc_score(data.RECARGA.iloc[v], p[v]) for _,v in folds])
        assert np.isclose(auc, expected[m], atol=1e-12, rtol=0)
    horizontal = .85*baselines['XGBP_06']+.15*baselines['MLP_S']
    assert np.isclose(np.mean([roc_auc_score(data.RECARGA.iloc[v],horizontal[v]) for _,v in folds]), .9189879136863282, atol=1e-12, rtol=0)
    parameters = {m: metadata[m]['parameters'] for m in MODELS[:-1]}
    return data, assignment, folds, inner, baselines, historical, parameters, sources


def artifacts(folder, names):
    return {name: digest(folder/name) for name in names}


def validate_receipt(folder, name, token):
    receipt = load_json(folder/name)
    assert receipt['context_token'] == token
    for path, expected in receipt['artifact_hashes'].items():
        assert digest(folder/path) == expected, folder/path
    return receipt


def probability(model, x):
    assert list(model.classes_) == [0, 1]
    p = np.asarray(model.predict_proba(x)[:,1], dtype=np.float64)
    assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
    return p


def index_hash(x):
    from hashlib import sha256
    return sha256(np.asarray(x, dtype='<i8').tobytes()).hexdigest()


def tree_fold(spec, fold, x, y, fit, valid, parameters, folder):
    p = dict(parameters)
    if p.get('missing') == 'nan': p['missing'] = np.nan
    model = {'XGBP_06': XGBClassifier, 'CAT_07': CatBoostClassifier, 'LGB_06': LGBMClassifier}[spec['modelo_base']](**p)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t = perf_counter(); model.fit(x.iloc[fit], y.iloc[fit]); fit_seconds = perf_counter()-t
        t = perf_counter(); pf, pv = probability(model,x.iloc[fit]), probability(model,x.iloc[valid]); inference = perf_counter()-t
        joblib.dump(model, folder/'modelo.joblib')
        reloaded = joblib.load(folder/'modelo.joblib')
        again = probability(reloaded,x.iloc[valid])
    np.testing.assert_array_equal(again,pv)
    if spec['modelo_base'] == 'XGBP_06':
        effective = json.loads(model.get_booster().save_config())
        device = effective['learner']['generic_param']['device']
        assert device.startswith('cuda') and model.get_booster().num_boosted_rounds()==300
    elif spec['modelo_base'] == 'CAT_07':
        effective = model.get_all_params(); device = effective['task_type']
        assert device=='CPU' and model.tree_count_==600
    else:
        effective = model.booster_.params; device = effective['device_type']
        assert device=='cpu' and model.n_estimators_==300
    save_json(folder/'parametros_efectivos.json', effective)
    row = {'auc_ajuste':float(roc_auc_score(y.iloc[fit],pf)), 'segundos_ajuste':fit_seconds,
           'segundos_prediccion':inference,'segundos_totales':perf_counter()-start,
           'dispositivo':device,'recarga_modelo_max_diferencia':float(np.max(np.abs(again-pv))),
           'warnings':[{'tipo':w.category.__name__,'mensaje':str(w.message)} for w in caught]}
    return pv, row, ['modelo.joblib','parametros_efectivos.json']


def neural_fold(spec, fold, x, y, fit, valid, internal, out, folder, device, token):
    selection_record = folder/'seleccion.json'
    if selection_record.exists():
        selected = validate_receipt(folder,'seleccion.json',token)
    else:
        # La función histórica se conserva intacta. El selector se promueve solo tras completar su ajuste.
        temp_parent = out/'00_temporal'; temp_parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=temp_parent) as temp:
            epochs, executed, best, seconds, _ = fit_selection(spec['id'], MLP_CONFIG['architectures']['MLP_S'],
                fold,x,y.to_numpy(),internal,Path(temp),device)
            source = Path(temp)/'modelos'/spec['id']/f'fold_{fold}'
            assert out.resolve() in source.resolve().parents and out.resolve() in folder.resolve().parents
            shutil.copytree(source,folder,dirs_exist_ok=True)
        selected = {'context_token':token,'epocas_seleccionadas':epochs,'epocas_ejecutadas_internas':executed,
                    'mejor_loss_interna':best,'segundos_seleccion':seconds,
                    'artifact_hashes':artifacts(folder,['seleccion_interna.pt','preprocesador_interno.joblib','historial_interno.csv'])}
        save_json(selection_record,selected)
    pv, stats, _ = fit_refit(spec['id'], MLP_CONFIG['architectures']['MLP_S'],fold,
        selected['epocas_seleccionadas'],x,y.to_numpy(),fit,valid,out,list(x_columns:=load_json(out/'configuraciones.json')['specs'][spec['id']]['features']),device)
    stats.update({k:selected[k] for k in ['epocas_seleccionadas','epocas_ejecutadas_internas','mejor_loss_interna','segundos_seleccion']})
    stats['segundos_ajuste'] = stats['segundos_seleccion']+stats['segundos_reajuste']
    stats['segundos_totales'] = stats['segundos_ajuste']+stats['segundos_prediccion']
    stats.update(dispositivo=str(device),semilla_seleccion=10000+fold,semilla_reajuste=20000+fold,
                 n_ajuste_interno=len(internal[0]),n_validacion_interna=len(internal[1]),warnings=[])
    return pv,stats,['seleccion.json','seleccion_interna.pt','preprocesador_interno.joblib','historial_interno.csv',
                     'modelo.pt','preprocesador.joblib','historial_reajuste.csv']


def run_screening(out=None):
    import hashlib
    start=perf_counter()
    data, assignment, folds, inner, baselines, historical, parameters, sources = read_context()
    assert torch.cuda.is_available(), 'El protocolo histórico requiere CUDA para XGBoost/MLP; revisar hardware antes de cambiar backend.'
    torch.set_num_threads(4); seed_everything(42)
    device=torch.device('cuda')
    print('GPU:',torch.cuda.get_device_name(0),'| XGBoost CUDA:',build_info().get('USE_CUDA'),flush=True)
    specs=specifications()
    schemas={s['id']:{**s,**FeatureConfig((s['familia'],),s['modo']).to_dict(),
                     'features':feature_names(FeatureConfig((s['familia'],),s['modo']))} for s in specs}
    config={'specs':schemas,'parameters_boosters':parameters,'parameters_mlp':MLP_CONFIG,
            'backend':{'XGBP_06':'cuda','CAT_07':'CPU','LGB_06':'cpu','MLP_S':'cuda'},
            'backend_changed':False,'backend_decision':'Prioridad a comparación de representación; CPU histórica ya rápida para CAT/LGB. Sin controles adicionales de backend ni instalaciones.',
            'ensemble_weights':{'booster':.85,'MLP_S':.15},
            'exploratory_practical_delta_auc':.00005,'consistent_folds':4,
            'classification_rule':'Prometedora si delta > 0.00005 y >=4 folds; perjudicial si delta < -0.00005 y >=4 pérdidas; resto incierta/neutra. Pérdidas y poblaciones anotadas, sin veto automático.',
            'source_train_sha256':digest(ROOT/'00_data/split_80_20/train.csv')}
    code_paths=[Path(__file__),PHASE/'soporte/feature_engineering.py',ROOT/'08_Benchmark_MLP/soporte/benchmark_mlp.py']
    code_hashes={relative(p):digest(p) for p in code_paths}
    token=hashlib.sha256(json.dumps({'config':config,'sources':sources,'code':code_hashes},sort_keys=True).encode()).hexdigest()
    if out is None:
        out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('FE_SCREEN_%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True)
        save_json(out/'configuraciones.json',config)
        save_json(out/'manifiesto_entrenamiento.json',{'status':'running','created_at_utc':datetime.now(timezone.utc).isoformat(),
            'context_token':token,'sources':sources,'code_hashes':code_hashes,'rows':len(data),
            'specifications':len(specs),'expected_external_fits':145,'expected_neural_selection_fits':40,
            'holdout_used':False,'kaggle_test_used':False,'original_full_train_used':False,
            'historical_baselines_retrained':False,'submission_performed':False,
            'versions':{'python':platform.python_version(),**{p:version(p) for p in ['torch','xgboost','catboost','lightgbm','numpy','pandas','scikit-learn']}},
            'hardware':{'gpu':torch.cuda.get_device_name(0),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
                        'cpu_threads_per_model':4,'xgboost_build':build_info()}})
        arrays={f'fold_{f}_{key}':ix for f,(a,b) in enumerate(folds,1) for key,ix in [('fit',a),('validation',b)]}
        arrays.update({f'fold_{f}_inner_{key}':ix for f,(a,b) in inner.items() for key,ix in [('fit',a),('validation',b)]})
        np.savez_compressed(out/'particiones.npz',**arrays)
    else:
        out=Path(out); assert load_json(out/'manifiesto_entrenamiento.json')['context_token']==token
        assert load_json(out/'configuraciones.json')==config
    print('EJECUCION',relative(out),flush=True)
    # Cada predicción congelada mantiene ID, y y fold en el mismo orden antes de mezclar.
    combined=data[['ID','RECARGA','EDAD','ANTIG']].copy(); combined.insert(0,'row_index',np.arange(len(data)))
    combined['fold']=assignment
    for m,p in baselines.items(): combined[m]=p
    historical.to_csv(out/'metricas_referencias_por_fold.csv',index=False)
    y=data.RECARGA
    for spec in specs:
        cfg=FeatureConfig((spec['familia'],),spec['modo'])
        xframe=transform_features(data,cfg)  # Precisión original antes de cualquier float32.
        assert list(xframe.columns)==schemas[spec['id']]['features']
        if spec['familia']=='F02': assert int(xframe.ES_PICO_LLAMADAS_ANTERIORES.sum())==49225
        x=xframe.to_numpy(dtype=np.float64) if spec['modelo_base']=='MLP_S' else xframe
        p=np.full(len(data),np.nan)
        for fold,(fit,valid) in enumerate(folds,1):
            folder=out/'modelos'/spec['id']/f'fold_{fold}';folder.mkdir(parents=True,exist_ok=True)
            if (folder/'resultado.json').exists():
                rec=validate_receipt(folder,'resultado.json',token)
                saved=np.load(folder/'predicciones.npz')
                np.testing.assert_array_equal(saved['row_index'],valid)
                np.testing.assert_array_equal(saved['ID'],data.ID.iloc[valid])
                np.testing.assert_array_equal(saved['RECARGA'],y.iloc[valid])
                np.testing.assert_array_equal(saved['fold'],np.full(len(valid),fold))
                pv=saved['probabilidad']
                print(spec['id'],'fold',fold,'recuperado y verificado',flush=True)
            else:
                if spec['modelo_base']=='MLP_S':
                    pv,stats,files=neural_fold(spec,fold,x,y,fit,valid,inner[fold],out,folder,device,token)
                else:
                    pv,stats,files=tree_fold(spec,fold,x,y,fit,valid,parameters[spec['modelo_base']],folder)
                metric=simple_metrics(y.iloc[valid].to_numpy(),pv)
                row={**spec,'fold':fold,'n_ajuste':len(fit),'n_validacion':len(valid),'n_predictores':xframe.shape[1],
                     'auc_validacion':metric['roc_auc'],'log_loss':metric['log_loss'],'brier_score':metric['brier_score'],**stats}
                row['brecha_auc']=row['auc_ajuste']-row['auc_validacion']
                np.savez_compressed(folder/'predicciones.npz',row_index=valid,ID=data.ID.iloc[valid].to_numpy(),
                    RECARGA=y.iloc[valid].to_numpy(),fold=np.full(len(valid),fold),probabilidad=pv)
                rec={'context_token':token,'fit_index_sha256':index_hash(fit),'valid_index_sha256':index_hash(valid),
                     'metrics':row,'artifact_hashes':artifacts(folder,files+['predicciones.npz'])}
                save_json(folder/'resultado.json',rec)
                print(spec['id'],'fold',fold,f"AUC={row['auc_validacion']:.9f}",flush=True)
            assert rec['fit_index_sha256']==index_hash(fit) and rec['valid_index_sha256']==index_hash(valid)
            p[valid]=pv
            gc.collect(); torch.cuda.empty_cache()
        assert np.isfinite(p).all(); combined[spec['id']]=p
        # Tabla parcial recuperable; no vuelve a abrir otros datos ni ajusta referencias.
        combined.to_csv(out/'predicciones_oof.csv',index=False,float_format='%.17g')
    for path,expected in sources.items(): assert digest(ROOT/path)==expected,path
    manifest=load_json(out/'manifiesto_entrenamiento.json')
    manifest.update(status='complete',completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    invocation_seconds=perf_counter()-start,external_fits_verified=145,neural_selections_verified=40)
    receipt_files=list((out/'modelos').glob('*/fold_*/resultado.json'))
    assert len(receipt_files)==145
    manifest['artifact_hashes']={p.relative_to(out).as_posix():digest(p) for p in receipt_files+[out/'configuraciones.json',out/'particiones.npz',out/'predicciones_oof.csv',out/'metricas_referencias_por_fold.csv']}
    save_json(out/'manifiesto_entrenamiento.json',manifest)
    print('SCREENING COMPLETO',relative(out),flush=True)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args()
    run_screening(args.resume)
