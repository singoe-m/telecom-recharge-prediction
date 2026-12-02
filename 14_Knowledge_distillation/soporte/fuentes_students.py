"""Carga de targets verificados y referencias OOF; nunca deserializa teachers."""
from pathlib import Path
import numpy as np
import pandas as pd
from contexto import (ROOT, PHASE, SUB, REOPT, CORRESPONDENCIA, COMBINACIONES,
    contexto, load, read_csv, digest, hash_indices, snapshot_sub, particion, rel, check_probability)

TEACHERS=PHASE/'00_resultados/KD_TEACHERS_01'
WEIGHTS=ROOT/'11_Reoptimizacion_de_modelos/00_resultados/PESOS_FINAL_20261201_010941_479106'
BENCH=ROOT/'13_Benchmark_computacional/00_resultados/TEACHER_20261201_170529_036133'

def leer_targets(teacher_run=TEACHERS):
    run=Path(teacher_run);data,assignment,cfg,sources=contexto()
    manifest=load(run/'manifiesto.json');plan=load(run/'plan_congelado.json')
    assert manifest['status']=='complete' and manifest['ajustes_completos']==70
    assert manifest['auditoria']['estado']=='PASS' and manifest['student_ajustes_en_este_notebook']==0
    assert digest(run/'plan_congelado.json')==manifest['configuracion_sha256']
    assert plan['sources']==sources and plan['configuracion_teacher']==cfg
    assert hash_indices(data.ID)==plan['train_ids_sha256']
    assert hash_indices(data.RECARGA)==plan['train_labels_sha256']
    assert hash_indices(assignment)==plan['folds_sha256']
    for path,h in plan['code_hashes'].items():assert digest(ROOT/path)==h,path
    assert snapshot_sub()==load(run/'proteccion_SUB004.json')
    path=run/'datasets_destilacion/manifiesto.json'
    assert digest(path)==manifest['datasets_manifest_sha256']
    targets_manifest=load(path);assert targets_manifest['context_token']==plan['context_token']
    assert len(targets_manifest['contextos'])==5
    tracked={rel(run/'plan_congelado.json'):digest(run/'plan_congelado.json'),rel(path):digest(path)}
    targets={};occurrences=np.zeros(len(data),dtype=int)
    for record in targets_manifest['contextos']:
        outer=record['outer_fold'];p=ROOT/record['dataset']
        assert digest(p)==record['sha256'];tracked[rel(p)]=digest(p)
        d=read_csv(p);fit=np.flatnonzero(assignment!=outer);valid=np.flatnonzero(assignment==outer)
        np.testing.assert_array_equal(d.row_index,fit);np.testing.assert_array_equal(d.ID,data.ID.iloc[fit])
        np.testing.assert_array_equal(d.RECARGA,data.RECARGA.iloc[fit]);np.testing.assert_array_equal(d.fold,assignment[fit])
        assert d.outer_fold.eq(outer).all() and d.ID.is_unique and len(d)==record['filas']
        assert set(d.ID).isdisjoint(set(data.ID.iloc[valid]))
        origins={v['target_fold']:v for v in record['origenes']}
        assert set(origins)==set(CORRESPONDENCIA[outer])
        for f,t in CORRESPONDENCIA[outer].items():
            part=d.loc[d.fold.eq(f)];teacher_fit,_=particion(data,assignment,t)
            origin=origins[f]
            assert origin['teacher']==t and part.teacher_id.eq(t).all()
            assert origin['teacher_fit_indices_sha256']==hash_indices(teacher_fit)
            assert origin['target_ids_sha256']==hash_indices(part.ID)
            assert origin['external_ids_sha256']==hash_indices(data.ID.iloc[valid])
            assert set(data.ID.iloc[teacher_fit]).isdisjoint(set(part.ID)|set(data.ID.iloc[valid]))
        check_probability(d.p_teacher);targets[outer]=d;occurrences[fit]+=1
    assert set(targets)=={1,2,3,4,5} and (occurrences==4).all()
    return data,assignment,cfg,targets,{**sources,**tracked}

def referencias(data,assignment,cfg):
    """Solo evaluación: estas probabilidades no entran en la función de entrenamiento."""
    sub=load(SUB/'manifiesto.json');wm=load(WEIGHTS/'manifiesto.json')
    assert digest(WEIGHTS/'manifiesto.json')==sub['source_parent_manifest_sha256']
    p=WEIGHTS/'predicciones_finalistas.csv';assert digest(p)==wm['artifact_hashes'][p.name]
    w=read_csv(p,usecols=['row_index','ID','RECARGA','fold','W00300'])
    nt=load(REOPT/'manifiesto_entrenamiento.json')
    assert digest(REOPT/'manifiesto_entrenamiento.json')==wm['sources'][rel(REOPT/'manifiesto_entrenamiento.json')]
    n1=next(c for c in cfg['components'] if c['alias']=='N1')
    p1=ROOT/n1['source_run']/'predicciones_oof.csv'
    assert p1.parent==REOPT and digest(p1)==nt['artifact_hashes'][p1.name]
    n=read_csv(p1,usecols=['row_index','ID','RECARGA','fold',n1['source_column']])
    out=data[['ID','RECARGA','EDAD','ANTIG']].copy();out.insert(0,'row_index',np.arange(len(data)));out['fold']=assignment
    for d in [w,n]:
        for column in ['row_index','ID','RECARGA','fold']:np.testing.assert_array_equal(d[column],out[column])
    out['W00300']=check_probability(w.W00300);out['N1_historico']=check_probability(n[n1['source_column']])
    benchmark=load(BENCH/'manifiesto.json');assert benchmark['status']=='complete'
    paths=[BENCH/name for name in ['metricas_resumen.csv','metricas_estructura.csv','metricas_memoria.csv']]
    for path in paths:assert digest(path)==benchmark['artifact_hashes'][path.name]
    tracked={rel(v):digest(v) for v in [WEIGHTS/'manifiesto.json',p,REOPT/'manifiesto_entrenamiento.json',p1,
        BENCH/'manifiesto.json',*paths]}
    return out,tracked
