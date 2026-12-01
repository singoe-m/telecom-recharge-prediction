"""Búsqueda A–D acotada de pesos OOF; sin modelos, entrenamiento o inferencia."""
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ensemble_multibooster import (ROOT,PHASE,META,COMPONENTS,SCREEN,COMBO,REOPT,
    digest,save_json,load_json,relative,score)

PARENT = PHASE/'00_resultados/MULTIBOOST_20261130_233446_008946'
KEYS = ['C1','C2','C3','X1','L1','N1','N2']
FAMILIES = ['CAT','XGB','LGB','MLP']
ARCHITECTURES = ['Completa','Compacta','Minima']
REFERENCES = ['REF_PRE_FE','REF_FAMILIAS','REF_REOPT','H_C4_X1_L1__N4']
BASELINE_IDS = {'Completa':'H_C4_X1_L1__N4','Compacta':'H_C3_X1_L1__N4','Minima':'H_C1_X1_L1__N1'}
PRIMARY = BASELINE_IDS['Completa']
BASE_EXTERNAL = (F(17,60),F(17,60),F(17,60),F(3,20))
PROTOCOL = {'architectures':ARCHITECTURES,'grid_step':'.10','grid_points_per_architecture':286,
    'additional_historical_reference_per_architecture':1,'B_regions':2,'B_region_L1_separation':'.30',
    'B_rounds':2,'B_step':'.025','B_max_family_displacement':'.10','B_max_new_per_architecture':150,
    'B_round1_transfers':['.025','.05','.075','.10'],'B_round2_transfers':['.025','.05'],
    'C_external_regions':2,'C_cat_grid_step':'.25','C_cat_include_uniform':True,
    'C_neural_grid':['0','.25','.5','.75','1'],'C_order':'CAT, MLP, una revisión local CAT de .25; Compacta solo MLP',
    'D_max_new_per_architecture':50,'D_step':'.01','D_centers':3,'D_additional_best_neighborhood_checks':1,
    'competitive_auc_tolerance':.000025,'stable_min_coverage':.75,'stable_min_neighbors':6,
    'recommendation_neighbor_mean_tolerance':.00001,'batch_size':12,'cpu_threads':4,
    'lofo_pool':'Solo A: cuadrícula fija .10 + referencia predefinida; internas históricas',
    'lofo_ties':'media 4 folds; menos componentes; clave de pesos y arquitectura, sin pérdidas del fold omitido',
    'final_refit_policy':'No se ejecuta. Parámetros y épocas por fold se conservan; propuesta fija: mediana de épocas y semilla de reajuste del fold 1.',
    'new_training':0,'models_loaded':False,'inference':False,'holdout_used':False,'kaggle_test_used':False}


def frac(v):return v if isinstance(v,F) else F(str(v))


def point(arch,outer=BASE_EXTERNAL,cat=None,neural=None):
    cat=cat or ((F(1,3),)*3 if arch=='Completa' else ((F(0),F(0),F(1)) if arch=='Compacta' else (F(1),F(0),F(0))))
    return {'arch':arch,'outer':tuple(map(frac,outer)),'cat':tuple(map(frac,cat)),
        'neural':frac(neural if neural is not None else (1 if arch=='Minima' else '.5'))}


def effective(p):
    w=p['outer'];a=p['cat'];b=p['neural']
    assert min(w)>=0 and sum(w)==1 and min(a)>=0 and sum(a)==1 and 0<=b<=1
    if p['arch']=='Compacta':assert a==(F(0),F(0),F(1))
    if p['arch']=='Minima':assert a==(F(1),F(0),F(0)) and b==1
    result=tuple([w[0]*v for v in a]+[w[1],w[2],w[3]*b,w[3]*(1-b)])
    assert sum(result)==1 and min(result)>=0
    return result


def key(p):return '|'.join(str(v) for v in effective(p))
def pack(p):return {k:([str(v) for v in p[k]] if k in ['outer','cat'] else str(p[k])) for k in p}
def unpack(p):return point(p['arch'],p['outer'],p['cat'],p['neural'])


def grid(arch):
    rows=[point(arch,[F(a,10),F(b,10),F(c,10),F(10-a-b-c,10)])
        for a in range(11) for b in range(11-a) for c in range(11-a-b)]
    assert len(rows)==286 and len({key(p) for p in rows})==286
    rows.append(point(arch));return rows


def transfer(p,steps,anchor=None,maximum=None):
    rows=[]
    for i,j in combinations(range(4),2):
        for step in steps:
            for sign in [-1,1]:
                w=list(p['outer']);w[i]+=sign*frac(step);w[j]-=sign*frac(step)
                if min(w)<0:continue
                if anchor is not None and max(abs(a-b) for a,b in zip(w,anchor['outer']))>frac(maximum):continue
                rows.append(point(p['arch'],w,p['cat'],p['neural']))
    return rows


def code_hashes():
    files=[Path(__file__),PHASE/'soporte/analisis_ponderaciones.py',PHASE/'soporte/ensemble_multibooster.py',
        ROOT/'10_Feature_engineering/soporte/blending_componentes.py',
        ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']
    return {relative(p):digest(p) for p in files}


def notebook_hash():
    n=load_json(PHASE/'notebooks/03_optimizacion_ponderaciones.ipynb')
    return sha256(json.dumps([(c['cell_type'],c['source']) for c in n['cells']],ensure_ascii=False).encode()).hexdigest()


def load_inputs():
    sources={}
    def checked(path,expected=None):
        actual=digest(path)
        if expected is not None:assert actual==expected,path
        sources[relative(path)]=actual;return path
    m=load_json(checked(PARENT/'manifiesto.json'));assert m['status']=='complete' and m['rows']==117043
    for name,h in {**m['sources'],**m['code_hashes']}.items():checked(ROOT/name,h)
    def parent_csv(name,**kwargs):return pd.read_csv(checked(PARENT/name,m['artifact_hashes'][name]),float_precision='round_trip',**kwargs)
    config=load_json(checked(PARENT/'configuraciones.json',m['artifact_hashes']['configuraciones.json']))
    summaries=parent_csv('metricas_todas_configuraciones.csv').set_index('id');folds=parent_csv('metricas_por_fold.csv')
    compatible={k:{k:F(1)} for k in KEYS}
    compatible.update({k:{a:F(v).limit_denominator(100000) for a,v in w.items()} for k,w in config['intrafamily'].items()})
    for s in config['trees']+config['horizontal']:
        if set(s['weights'])<=set(KEYS):
            w={k:F(v).limit_denominator(100000) for k,v in s['weights'].items()}
            assert all(abs(float(w[k])-v)<1e-15 for k,v in s['weights'].items())
            compatible[s['id']]=w
    cols=list(dict.fromkeys([*META,'pico',*compatible,*REFERENCES,*BASELINE_IDS.values()]))
    saved=parent_csv('predicciones_oof.csv',usecols=cols)
    data=saved[[*META,'pico']].copy();assert len(data)==117043 and data.ID.is_unique and set(data.fold)=={1,2,3,4,5}
    np.testing.assert_array_equal(data.row_index,np.arange(len(data)))
    assert data.notna().all().all() and set(data.RECARGA)=={0,1}
    old=ROOT/'05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv'
    original=pd.read_csv(checked(old,m['sources'][relative(old)]),usecols=['ID','RECARGA','fold'])
    for col in ['ID','RECARGA','fold']:np.testing.assert_array_equal(data[col],original[col])
    matrix=saved[KEYS].to_numpy(dtype=np.float64)
    assert np.isfinite(matrix).all() and ((matrix>=0)&(matrix<=1)).all()
    historical={}
    for name,w in compatible.items():
        k='|'.join(str(w.get(a,F(0))) for a in KEYS);row=summaries.loc[name]
        fs=folds.loc[folds.id.eq(name)].sort_values('fold');assert fs.fold.tolist()==[1,2,3,4,5]
        historical.setdefault(k,{'name':name,'metrics':{c:float(row[c]) for c in
            ['auc_cv_media','auc_cv_std','auc_cv_min','auc_cv_max','auc_oof_agrupado','log_loss_oof','brier_oof']},
            'folds':fs[['fold','roc_auc','log_loss','brier_score']].to_dict('records'),'p':saved[name].to_numpy(dtype=np.float64)})
    for name,v in [('REF_PRE_FE',.9189879136863282),('REF_FAMILIAS',.919998463691),
        ('REF_REOPT',.920036873088),(PRIMARY,.920310858514)]:
        assert np.isclose(summaries.loc[name,'auc_cv_media'],v,atol=1e-12,rtol=0)
    component_metadata={}
    for alias in KEYS:
        run,name=COMPONENTS[alias];folder={'screen':SCREEN,'combo':COMBO,'reopt':REOPT}[run]
        t=load_json(checked(folder/'manifiesto_entrenamiento.json',m['sources'][relative(folder/'manifiesto_entrenamiento.json')]))
        cfg=load_json(checked(folder/'configuraciones.json',m['sources'][relative(folder/'configuraciones.json')]))
        spec=cfg['specs'][name];base=spec['modelo_base']
        params=spec['parameters'] if run=='reopt' else cfg['parameters_boosters'][base]
        artifacts=[]
        for f in range(1,6):
            rp=folder/'modelos'/name/f'fold_{f}'/'resultado.json';receipt=load_json(checked(rp,t['artifact_hashes'][rp.relative_to(folder).as_posix()]))
            model_file='modelo.pt' if base=='MLP_S' else 'modelo.joblib'
            a={'fold':f,'model_path':relative(rp.parent/model_file),'model_sha256':receipt['artifact_hashes'][model_file]}
            if base=='MLP_S':
                a.update(preprocessor_path=relative(rp.parent/'preprocesador.joblib'),
                    preprocessor_sha256=receipt['artifact_hashes']['preprocesador.joblib'],
                    selected_epochs=receipt['metrics']['epocas_seleccionadas'],refit_seed=receipt['metrics']['semilla_reajuste'])
            artifacts.append(a)
        component_metadata[alias]={'modelo':base,'familias':spec['families'],'features':spec['features'],
            'f07_mode':'add' if 'F07' in spec['families'] else None,'parametros':params,
            'source_run':relative(folder),'source_column':name,'fold_artifacts':artifacts}
    return data,matrix,saved,historical,summaries,folds,component_metadata,sources


class Book:
    def __init__(self,inputs,out,token):
        self.data,self.matrix,self.saved,self.historical,self.refs,self.ref_folds,self.metadata,self.sources=inputs
        self.out=out;self.token=token
        path=out/'estado_busqueda.json'
        self.state=load_json(path) if path.exists() else {'token':token,'records':{},'queries':[],'steps':{}}
        assert self.state['token']==token
        self.records=self.state['records'];self.queries=self.state['queries']
        self.arch_seen={a:{q['key'] for q in self.queries if q['arch']==a} for a in ARCHITECTURES}
        self.ref_auc=self.ref_folds.loc[self.ref_folds.id.eq(PRIMARY)].sort_values('fold').roc_auc.to_numpy()

    def evaluate(self,arch,stage,points,limit=None):
        result=[];seen=set();pending=[];new_count=0
        for p in points:
            k=key(p)
            if k in seen:continue
            seen.add(k)
            is_new=k not in self.arch_seen[arch]
            if is_new and limit is not None and new_count>=limit:continue
            if is_new:new_count+=1
            result.append(p);self.arch_seen[arch].add(k)
            self.queries.append({'arch':arch,'stage':stage,'key':k,'point':pack(p),
                'new_for_architecture':is_new,'cache_hit':k in self.records or k in self.historical})
            if k not in self.records:pending.append((k,p))
        for start in range(0,len(pending),PROTOCOL['batch_size']):
            chunk=pending[start:start+PROTOCOL['batch_size']]
            weights=np.array([[float(v) for v in effective(p)] for _,p in chunk],dtype=np.float64)
            with threadpool_limits(limits=4):predictions=self.matrix@weights.T
            assert predictions.dtype==np.float64 and np.isfinite(predictions).all()
            assert ((predictions>=0)&(predictions<=1)).all()
            for j,(k,p) in enumerate(chunk):
                if k in self.historical:
                    h=self.historical[k];metrics,folds=h['metrics'],h['folds'];origin=h['name']
                else:metrics,folds=score(self.data,predictions[:,j]);origin=None
                auc=np.array([r['roc_auc'] for r in folds]);d=auc-self.ref_auc
                self.records[k]={'id':f'W{len(self.records)+1:05d}','key':k,'point':pack(p),
                    'first_stage':stage,'first_architecture':arch,'weights':weights[j].tolist(),
                    'n_componentes':int((weights[j]>0).sum()),'source_reused':origin,**metrics,
                    'folds':folds,'delta_auc_vs_multibooster':float(d.mean()),'folds_mejora':int((d>0).sum()),
                    'peor_delta_fold':float(d.min())}
            print(arch,stage,f'{min(start+len(chunk),len(pending))}/{len(pending)} configuraciones pendientes',flush=True)
        return result

    def order(self,p):
        r=self.records[key(p)];return (-r['auc_cv_media'],r['log_loss_oof'],r['brier_oof'],r['n_componentes'],key(p))

    def best(self,points):return min(points,key=self.order)

    def regions(self,points,n=2,separation=F(3,10)):
        selected=[]
        for p in sorted(points,key=self.order):
            if all(sum(abs(a-b) for a,b in zip(p['outer'],q['outer']))>=separation for q in selected):selected.append(p)
            if len(selected)==n:break
        return selected

    def step(self,name,fn):
        if name in self.state['steps']:return [unpack(p) for p in self.state['steps'][name]]
        points=fn();self.state['steps'][name]=[pack(p) for p in points]
        save_json(self.out/'estado_busqueda.json',self.state);return points

    def probability(self,p):
        k=key(p)
        if k in self.historical:return self.historical[k]['p']
        with threadpool_limits(limits=4):return self.matrix@np.array([float(v) for v in effective(p)],dtype=np.float64)


def stage_b(book,arch,a):
    anchors=book.regions(a);all_points=[];used=0
    for anchor in anchors:
        rows=book.evaluate(arch,'B1',[anchor,*transfer(anchor,[F(1,40),F(1,20),F(3,40),F(1,10)],anchor,F(1,10))],limit=150-used)
        used+=sum(q['new_for_architecture'] for q in book.queries[-len(rows):]);all_points.extend(rows)
    for anchor in anchors:
        nearby=[p for p in all_points if max(abs(x-y) for x,y in zip(p['outer'],anchor['outer']))<=F(1,10)]
        center=book.best([anchor,*nearby])
        rows=book.evaluate(arch,'B2',transfer(center,[F(1,40),F(1,20)],anchor,F(1,10)),limit=150-used)
        used+=sum(q['new_for_architecture'] for q in book.queries[-len(rows):]) if rows else 0;all_points.extend(rows)
    assert used<=150
    return all_points


def cat_neighbors(a):
    result=[]
    for i,j in combinations(range(3),2):
        for sign in [-1,1]:
            w=list(a);w[i]+=sign*F(1,4);w[j]-=sign*F(1,4)
            if min(w)>=0:result.append(tuple(w))
    return result


def stage_c(book,arch,previous):
    regions=book.regions(previous,separation=F(1,10));results=[]
    if arch=='Minima':return [book.best(previous)]
    cats=[(F(a,4),F(b,4),F(4-a-b,4)) for a in range(5) for b in range(5-a)]+[(F(1,3),)*3]
    assert len(cats)==16
    for region in regions:
        if arch=='Completa':
            rows=book.evaluate(arch,'C_CAT',[point(arch,region['outer'],a,region['neural']) for a in cats]);results.extend(rows);center=book.best(rows)
        else:center=region
        rows=book.evaluate(arch,'C_MLP',[point(arch,center['outer'],center['cat'],F(b,4)) for b in range(5)]);results.extend(rows);center=book.best(rows)
        if arch=='Completa':
            rows=book.evaluate(arch,'C_CAT_REVISION',[center,*[point(arch,center['outer'],a,center['neural']) for a in cat_neighbors(center['cat'])]])
            results.extend(rows)
    return results


def stage_d(book,arch,previous,b_points):
    best=book.best(previous);outers=[best,*book.regions(b_points,separation=F(1,10))]
    centers=[]
    for p in outers:
        candidate=point(arch,p['outer'],best['cat'],best['neural'])
        if key(candidate) not in {key(q) for q in centers}:centers.append(candidate)
    candidates=[q for p in centers[:3] for q in [p,*transfer(p,[F(1,100)])]]
    rows=book.evaluate(arch,'D',candidates,limit=50)
    used=sum(q['new_for_architecture'] for q in book.queries[-len(rows):]) if rows else 0
    center=book.best(rows)
    more=book.evaluate(arch,'D_ESTABILIDAD',transfer(center,[F(1,100)]),limit=50-used)
    extra=sum(q['new_for_architecture'] for q in book.queries[-len(more):]) if more else 0
    assert used+extra<=50
    return [*rows,*more]


def run(out=None):
    inputs=load_inputs();sources=inputs[-1];codes=code_hashes()
    token=sha256(json.dumps({'protocol':PROTOCOL,'sources':sources,'code':codes},sort_keys=True).encode()).hexdigest()
    if out is None:
        out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('PESOS_FINAL_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
        save_json(out/'protocolo.json',PROTOCOL)
        save_json(out/'manifiesto.json',{'status':'running','token':token,'sources':sources,'code_hashes':codes,
            'notebook_source_sha256':notebook_hash(),'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'new_model_fit_count':0,'models_loaded':False,'inference_performed':False,
            'holdout_used':False,'kaggle_test_used':False,'failures':[]})
    else:
        out=Path(out);assert load_json(out/'manifiesto.json')['token']==token
    book=Book(inputs,out,token)
    try:
        for arch in ARCHITECTURES:
            a=book.step('A_'+arch,lambda:book.evaluate(arch,'A',grid(arch)))
            b=book.step('B_'+arch,lambda:stage_b(book,arch,a))
            c=book.step('C_'+arch,lambda:stage_c(book,arch,[*a,*b]))
            book.step('D_'+arch,lambda:stage_d(book,arch,[*a,*b,*c],[*a,*b]))
        from analisis_ponderaciones import analyze
        analyze(book)
    except BaseException as exc:
        m=load_json(out/'manifiesto.json');m['status']='interrupted';m['failures'].append({'type':type(exc).__name__,'message':str(exc),'at_utc':datetime.now(timezone.utc).isoformat()});save_json(out/'manifiesto.json',m);raise
    return out


def get_or_run(run_id=None,new=False):
    if run_id:
        out=PHASE/'00_resultados'/run_id;assert out.resolve().parent==(PHASE/'00_resultados').resolve()
    else:
        paths=sorted((PHASE/'00_resultados').glob('PESOS_FINAL_*/manifiesto.json'));out=paths[-1].parent if paths and not new else None
    if out is None or load_json(out/'manifiesto.json')['status']!='complete':return run(out)
    from analisis_ponderaciones import verify
    verify(out);return out
