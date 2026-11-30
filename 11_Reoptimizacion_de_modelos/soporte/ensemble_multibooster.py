"""Ensemble multibooster desde OOF congeladas; CPU, cero modelos o inferencia."""
from datetime import datetime, timezone
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT/'11_Reoptimizacion_de_modelos'
FE = ROOT/'10_Feature_engineering'
sys.path.insert(0,str(FE/'soporte'))
from blending_componentes import score
from diagnostico_features import populations, digest, save_json
from metricas_oof import metricas_segmento, descomponer_auc

SCREEN = FE/'00_resultados/FE_SCREEN_20261130_185545_376826'
BLEND = FE/'00_resultados/FE_BLEND_COMPONENTES_20261130_211947_671969'
COMBO = FE/'00_resultados/FE_COMBINACION_20261130_215335_671010'
REOPT = PHASE/'00_resultados/REOPT_20261130_223718_022588'
META = ['row_index','ID','RECARGA','EDAD','ANTIG','fold']
AGG = ['auc_cv_media','auc_cv_std','auc_cv_min','auc_cv_max','auc_oof_agrupado','log_loss_oof','brier_oof']
PRIMARY = 'REF_REOPT'
COMPONENTS = {
    'C1':('combo','CAT_F04_F06'), 'C2':('reopt','CAT_R05_F04_F06'),
    'C3':('screen','CAT_07_F06'), 'X1':('screen','XGBP_06_F04'),
    'L1':('reopt','LGB_R01_F06'), 'N1':('reopt','MLPS_R02_F03_F07'),
    'N2':('reopt','MLPS_R01_F03_F07'), 'N3':('combo','MLPS_F03_F07'),
}
REFERENCES = {
    'REF_PRE_FE':('blend','ENS_ORIGINAL_XGBP_06',.9189879136863282),
    'REF_FE':('blend','BLEND_CAT_07_F06__MLP_S_F07',.919920716528),
    'REF_FAMILIAS':('combo','E_C_CAT_F04_F06__MLPS_F03_F07',.919998463691),
    'REF_REOPT':('reopt','ENS__CAT_F04_F06__MLPS_R02_F03_F07',.920036873088),
}


def load_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def relative(path):return Path(path).resolve().relative_to(ROOT).as_posix()


def specifications():
    atomic={k:{k:Fraction(1)} for k in COMPONENTS}
    atomic['C4']={k:Fraction(1,3) for k in ['C1','C2','C3']}
    atomic['N4']={k:Fraction(1,2) for k in ['N1','N2']}
    def weights(groups):
        w={}
        for name,scale in groups:
            for k,v in atomic[name].items():w[k]=w.get(k,Fraction(0))+scale*v
        assert all(v>0 for v in w.values()) and sum(w.values())==1
        return {k:float(v) for k,v in sorted(w.items())}
    trees=[]
    for cat in ['C1','C2','C3','C4']:
        for extras in [[],['X1'],['L1'],['X1','L1']]:
            groups=[cat,*extras]
            trees.append({'id':'B_'+'_'.join(groups),'cat':cat,'groups':groups,
                'weights':weights([(g,Fraction(1,len(groups))) for g in groups])})
    for groups in [['X1'],['L1'],['X1','L1']]:
        trees.append({'id':'B_'+'_'.join(groups),'cat':None,'groups':groups,
            'weights':weights([(g,Fraction(1,len(groups))) for g in groups])})
    horizontal=[]
    for tree in trees:
        for neural in ['N1','N2','N3','N4']:
            groups=[(g,Fraction(85,100)/len(tree['groups'])) for g in tree['groups']]
            groups.append((neural,Fraction(15,100)))
            # Sin CatBoost en la mezcla, el control común es C1 + la misma red.
            cat=tree['cat'] or 'C1'
            horizontal.append({'id':tree['id'].replace('B_','H_',1)+'__'+neural,
                'tree':tree['id'],'neural':neural,'cat_reference':'H_'+cat+'__'+neural,
                'cat_reference_rule':'mismo CatBoost' if tree['cat'] else 'C1 común; mezcla sin CatBoost',
                'weights':weights(groups)})
    assert len(trees)==19 and len(horizontal)==76
    return atomic,trees,horizontal


def source_codes():
    return {relative(p):digest(p) for p in [Path(__file__),FE/'soporte/blending_componentes.py',
        FE/'soporte/diagnostico_features.py',ROOT/'05_Evaluacion_errores_SUB_001/metricas_oof.py']}


def notebook_hash():
    n=load_json(PHASE/'notebooks/02_ensemble_multibooster.ipynb')
    return sha256(json.dumps([(c['cell_type'],c['source']) for c in n['cells']],ensure_ascii=False).encode()).hexdigest()


def load_inputs():
    sources={};folders={'screen':SCREEN,'combo':COMBO,'reopt':REOPT,'blend':BLEND};manifests={}
    def checked(path,expected=None):
        h=digest(path)
        if expected is not None:assert h==expected,path
        sources[relative(path)]=h
        return path
    for name,folder in folders.items():
        if name=='blend':
            a=load_json(checked(folder/'manifiesto.json'));assert a['status']=='complete'
            manifests[name]=a
        else:
            t=load_json(checked(folder/'manifiesto_entrenamiento.json'))
            a=load_json(checked(folder/'manifiesto_analisis.json'))
            assert t['status']==a['status']=='complete'
            assert digest(folder/'manifiesto_entrenamiento.json')==a['training_manifest_sha256']
            assert not t['holdout_used'] and not t['kaggle_test_used'] and t['rows']==117043
            for path,h in t['code_hashes'].items():checked(ROOT/path,h)
            manifests[name]={**a,'artifact_hashes':{**t['artifact_hashes'],**a['artifact_hashes']},'sources':t['sources']}
    def csv(name,file):
        folder=folders[name];return pd.read_csv(checked(folder/file,manifests[name]['artifact_hashes'][file]),float_precision='round_trip')
    individual={k:csv(k,'predicciones_oof.csv') for k in ['screen','combo','reopt']}
    mixed={'blend':csv('blend','predicciones_oof.csv'),
        'combo':csv('combo','predicciones_ensembles.csv'),'reopt':csv('reopt','predicciones_ensembles.csv')}
    summaries={'screen':csv('screen','comparacion_general.csv'),
        'combo':csv('combo','metricas_ranking_individual.csv'),'reopt':csv('reopt','comparacion_general.csv')}
    summaries_mix={'blend':csv('blend','comparacion_general.csv'),
        'combo':csv('combo','comparacion_general.csv'),'reopt':csv('reopt','metricas_ensembles.csv')}
    folds={k:csv(k,'metricas_por_fold.csv') for k in folders}
    configs={k:load_json(checked(folders[k]/'configuraciones.json',manifests[k]['artifact_hashes']['configuraciones.json']))
             for k in ['screen','combo','reopt']}
    params=configs['screen']['parameters_boosters'];mlp=configs['screen']['parameters_mlp']
    assert configs['combo']['parameters_boosters']==configs['reopt']['historical_parameters']==params
    assert configs['combo']['parameters_mlp']==configs['reopt']['historical_mlp']==mlp
    families={'C1':['F04','F06'],'C2':['F04','F06'],'C3':['F06'],'X1':['F04'],
              'L1':['F06'],'N1':['F03','F07'],'N2':['F03','F07'],'N3':['F03','F07']}
    sizes={'C1':23,'C2':23,'C3':19,'X1':18,'L1':19,'N1':28,'N2':28,'N3':28}
    for alias,(run,name) in COMPONENTS.items():
        spec=configs[run]['specs'][name]
        assert spec['families']==families[alias] and len(spec['features'])==sizes[alias]
        assert not {'ID','RECARGA','fold'}&set(spec['features'])
        if alias in ['C2','L1']:
            expected=deepcopy(params['CAT_07' if alias=='C2' else 'LGB_06'])
            expected.update({'rsm':.8} if alias=='C2' else {'num_leaves':20})
            assert spec['parameters']==expected
        elif alias in ['N1','N2']:
            expected=deepcopy(mlp);expected['architectures']={'MLP_S':deepcopy(mlp['architectures']['MLP_S'])}
            if alias=='N1':expected['architectures']['MLP_S']['dropout']=.20
            else:expected['weight_decay']=.001
            assert spec['parameters']==expected
    data=individual['screen'][META].copy()
    assert len(data)==117043 and data.ID.is_unique and set(data.fold)=={1,2,3,4,5}
    np.testing.assert_array_equal(data.row_index,np.arange(len(data)))
    for frame in [*individual.values(),*mixed.values()]:
        for col in META:np.testing.assert_array_equal(frame[col],data[col])
    old=ROOT/'05_Evaluacion_errores_SUB_001/00_resultados/oof_predicciones_diagnostico.csv'
    expected=manifests['screen']['sources'][relative(old)]
    old_frame=pd.read_csv(checked(old,expected),usecols=['ID','RECARGA','fold'])
    for col in ['ID','RECARGA','fold']:np.testing.assert_array_equal(old_frame[col],data[col])
    partition_path=REOPT/'particiones.npz'
    partitions=np.load(checked(partition_path,manifests['reopt']['artifact_hashes']['particiones.npz']))
    for f in range(1,6):
        np.testing.assert_array_equal(partitions[f'fold_{f}_validation'],np.flatnonzero(data.fold.eq(f)))
        np.testing.assert_array_equal(partitions[f'fold_{f}_fit'],np.flatnonzero(data.fold.ne(f)))
    # Solo metadatos de diagnóstico. Nunca alimentan una fórmula de mezcla.
    train=ROOT/'00_data/split_80_20/train.csv';expected=manifests['reopt']['sources'][relative(train)]
    aux=pd.read_csv(checked(train,expected),usecols=['ID','RECARGA','SEGUNDOS_TRAFICO_ANTERIOR'],float_precision='round_trip')
    for col in ['ID','RECARGA']:np.testing.assert_array_equal(aux[col],data[col])
    data['pico']=np.isclose(aux.SEGUNDOS_TRAFICO_ANTERIOR,28938.672875,atol=1e-6,rtol=0)
    assert int(data.pico.sum())==49225
    probs={};cache={};origins={}
    def reuse(alias,run,name,frame,summary):
        probs[alias]=frame[name].to_numpy(dtype=np.float64)
        assert np.isfinite(probs[alias]).all() and ((probs[alias]>=0)&(probs[alias]<=1)).all()
        row=summary.set_index('id').loc[name]
        f=folds[run].loc[folds[run].id.eq(name)].sort_values('fold')
        assert f.fold.tolist()==[1,2,3,4,5]
        assert np.isclose(f.roc_auc.mean(),row.auc_cv_media,atol=1e-12,rtol=0)
        cache[alias]=({k:float(row[k]) for k in AGG},f[['fold','roc_auc','log_loss','brier_score']].to_dict('records'))
        origins[alias]={'run':relative(folders[run]),'column':name,'metricas_reutilizadas':True}
    for alias,(run,name) in COMPONENTS.items():reuse(alias,run,name,individual[run],summaries[run])
    for alias,(run,name,expected) in REFERENCES.items():
        reuse(alias,run,name,mixed[run],summaries_mix[run])
        assert np.isclose(cache[alias][0]['auc_cv_media'],expected,atol=1e-12,rtol=0)
    # Nueve horizontales coinciden exactamente con experimentos anteriores.
    known={'H_C1__N1':('reopt','ENS__CAT_F04_F06__MLPS_R02_F03_F07'),
        'H_C1__N2':('reopt','ENS__CAT_F04_F06__MLPS_R01_F03_F07'),
        'H_C1__N3':('combo','E_C_CAT_F04_F06__MLPS_F03_F07'),
        'H_C2__N3':('reopt','ENS__CAT_R05_F04_F06__MLPS_F03_F07'),
        'H_C3__N1':('reopt','ENS__CAT_07_F06__MLPS_R02_F03_F07'),
        'H_C3__N2':('reopt','ENS__CAT_07_F06__MLPS_R01_F03_F07'),
        'H_C3__N3':('combo','E_B_CAT_07_F06__MLPS_F03_F07'),
        'H_X1__N3':('combo','E_B_XGBP_06_F04__MLPS_F03_F07'),
        'H_L1__N3':('reopt','ENS__LGB_R01_F06__MLPS_F03_F07')}
    for alias,(run,name) in known.items():reuse(alias,run,name,mixed[run],summaries_mix[run])
    return data,probs,cache,origins,sources


def mix(probs,weights):
    assert set(weights)<=set(COMPONENTS) and all(v>=0 for v in weights.values())
    assert np.isclose(sum(weights.values()),1,atol=1e-15,rtol=0)
    p=np.zeros(len(next(iter(probs.values()))),dtype=np.float64)
    for k,v in sorted(weights.items()):p+=v*probs[k]
    assert p.dtype==np.float64 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p


def contrast(cache,name,ref):
    a,af=cache[name];b,bf=cache[ref]
    assert [r['fold'] for r in af]==[r['fold'] for r in bf]==[1,2,3,4,5]
    d=np.array([r['roc_auc']-s['roc_auc'] for r,s in zip(af,bf)])
    return {'delta_auc_cv':float(d.mean()),'folds_mejora':int((d>0).sum()),
        'delta_log_loss':a['log_loss_oof']-b['log_loss_oof'],'delta_brier':a['brier_oof']-b['brier_oof']},[
        {'id':name,'referencia':ref,'fold':f+1,'delta_auc':float(v)} for f,v in enumerate(d)]


def run():
    data,probs,cache,origins,sources=load_inputs();atomic,trees,horizontal=specifications()
    config={'components':{k:{'run':run,'column':col} for k,(run,col) in COMPONENTS.items()},
        'intrafamily':{k:{a:float(v) for a,v in atomic[k].items()} for k in ['C4','N4']},
        'trees':trees,'horizontal':horizontal,'references':REFERENCES,
        'tree_count':19,'horizontal_count':76,'new_model_fit_count':0,'models_loaded':False,
        'inference_performed':False,'features_reconstructed':False,'weights_optimized':False,
        'metadata_only_train_columns':['ID','RECARGA','SEGUNDOS_TRAFICO_ANTERIOR'],
        'cat_control_without_cat':'C1 + misma red; referencia común, no componente de la mezcla',
        'featured_rule':'top 3 horizontales + mejor por composición Cat/extra + top 3 arbóreos + C1/C2/C3/X1/L1 y cuatro referencias'}
    configs=[{'id':k,'weights':{a:float(v) for a,v in w.items()}} for k,w in atomic.items()]+trees+horizontal
    weights={s['id']:s['weights'] for s in configs}
    signatures={}
    for s in configs:
        name=s['id'];p=mix(probs,s['weights'])
        signature=tuple(sorted(s['weights'].items()))
        if name in probs:np.testing.assert_allclose(probs[name],p,rtol=0,atol=1e-15)
        else:probs[name]=p
        if name not in cache:
            if signature in signatures:
                alias=signatures[signature];cache[name]=cache[alias]
                origins[name]={'source_alias':alias,'metricas_reutilizadas':True}
            else:cache[name]=score(data,p);origins[name]={'metricas_reutilizadas':False}
        signatures.setdefault(signature,name)
    np.testing.assert_allclose(probs[PRIMARY],probs['H_C1__N1'],atol=1e-15,rtol=0)
    np.testing.assert_allclose(probs['REF_FAMILIAS'],probs['H_C1__N3'],atol=1e-15,rtol=0)
    delta_rows=[];contrasts=[]
    def add(name,ref,role):
        c,d=contrast(cache,name,ref);contrasts.append({'id':name,'referencia':ref,'contraste':role,**c})
        delta_rows.extend({**r,'contraste':role} for r in d)
        return c
    rows_t=[];rows_h=[]
    for s in trees:
        name=s['id'];best=max(s['weights'],key=lambda n:cache[n][0]['auc_cv_media'])
        c=add(name,PRIMARY,'maximo_historico');b=add(name,best,'mejor_componente')
        rows_t.append({'id':name,'cat':s['cat'],'n_modelos':len(s['weights']),**cache[name][0],
            'delta_auc_vs_maximo':c['delta_auc_cv'],'folds_mejora_maximo':c['folds_mejora'],
            'mejor_componente':best,'delta_auc_vs_mejor_componente':b['delta_auc_cv'],'folds_mejora_componente':b['folds_mejora']})
    for s in horizontal:
        name=s['id'];a=add(name,PRIMARY,'maximo_historico');b=add(name,s['tree'],'aporte_neuronal');c=add(name,s['cat_reference'],'cat_misma_red')
        rows_h.append({'id':name,'tree':s['tree'],'neural':s['neural'],'cat_reference':s['cat_reference'],
            'cat_reference_rule':s['cat_reference_rule'],'n_modelos':len(s['weights']),**cache[name][0],
            'delta_auc_vs_maximo':a['delta_auc_cv'],'folds_mejora_maximo':a['folds_mejora'],
            'delta_auc_vs_arboles':b['delta_auc_cv'],'folds_mejora_arboles':b['folds_mejora'],
            'delta_auc_vs_cat_misma_red':c['delta_auc_cv'],'folds_mejora_cat_misma_red':c['folds_mejora']})
    for ref in ['C1','C2','C3']:add('C4',ref,'promedio_cat_individual')
    for ref in ['N1','N2']:add('N4',ref,'promedio_neuronal_individual')
    for cat in ['C1','C2','C3','C4']:
        add('B_'+cat+'_X1','B_'+cat,'aporte_X1_a_CAT_arboles')
        add('B_'+cat+'_L1','B_'+cat,'aporte_L1_a_CAT_arboles')
        add('B_'+cat+'_X1_L1','B_'+cat+'_X1','aporte_L1_a_CAT_XGB_arboles')
        for neural in ['N1','N2','N3','N4']:
            suffix='__'+neural
            add('H_'+cat+'_X1_L1'+suffix,'H_'+cat+'_X1'+suffix,'aporte_L1_a_CAT_XGB_horizontal')
    for s in horizontal:
        if s['neural']=='N4':
            for neural in ['N1','N2']:add(s['id'],s['tree'].replace('B_','H_',1)+'__'+neural,'promedio_redes_en_horizontal')
        if s['tree'].startswith('B_C4'):
            for cat in ['C1','C2','C3']:add(s['id'],s['id'].replace('H_C4','H_'+cat,1),'promedio_cat_en_horizontal')
    for s in trees:
        if s['cat']=='C4':
            for cat in ['C1','C2','C3']:add(s['id'],s['id'].replace('B_C4','B_'+cat,1),'promedio_cat_en_arboles')
    def ranked(rows):
        frame=pd.DataFrame(rows).sort_values(['auc_cv_media','log_loss_oof','brier_oof','n_modelos','id'],ascending=[False,True,True,True,True])
        frame['ranking']=np.arange(1,len(frame)+1);return frame
    rank_t,rank_h=ranked(rows_t),ranked(rows_h)
    # Selección diagnóstica cerrada: máximos por estructura (con/sin Cat), no nuevos experimentos.
    tree_map={s['id']:'+'.join(s['groups'][1:]) if s['cat'] else '+'.join(s['groups']) for s in trees}
    hdiag=rank_h.copy();hdiag['composicion_extra']=hdiag.tree.map(tree_map)
    featured=list(dict.fromkeys([*rank_h.head(3).id,*hdiag.groupby('composicion_extra').head(1).id,
        *rank_t.head(3).id,'C1','C2','C3','X1','L1',*REFERENCES]))
    segment_rows=[];dec_rows=[];pair_rows=[];masks=populations(data)
    masks.update({'Pico llamadas anteriores':data.pico.to_numpy(),'Fuera del pico':~data.pico.to_numpy()})
    for name in featured:
        for group,mask in masks.items():
            def local(p):return metricas_segmento(pd.DataFrame({'RECARGA':data.RECARGA.to_numpy()[mask],'probabilidad':p[mask]}),group)
            r=local(probs[name]);ref=local(probs[PRIMARY])
            segment_rows.append({'id':name,'segmento':group,**{k:r[k] for k in ['n','positivos','negativos','tasa_recarga','roc_auc','log_loss','brier_score','estado']},
                'delta_auc_vs_maximo':r['roc_auc']-ref['roc_auc']})
        frame=data[['RECARGA','EDAD','ANTIG']].copy();frame['probabilidad']=probs[name]
        frame['edad_grupo']=np.where(data.EDAD.eq(80),'EDAD=80','Otras edades')
        frame['antig_grupo']=np.select([data.ANTIG.le(3),data.ANTIG.le(12)],['Nuevos','Medios'],default='Antiguos')
        frame['cruce']=frame.edad_grupo+' | '+frame.antig_grupo
        for col,dim in [('edad_grupo','Edad'),('antig_grupo','Antigüedad'),('cruce','Edad × antigüedad')]:
            pairs,dec=descomponer_auc(frame,col,dim);pairs['id']=name;dec['id']=name;pair_rows.append(pairs);dec_rows.append(dec)
    corr=[];base=pd.DataFrame({k:probs[k] for k in COMPONENTS});residual=base.rsub(data.RECARGA.to_numpy(),axis=0)
    for target,frame in [('probabilidades',base),('residuos',residual)]:
        for method in ['pearson','spearman']:
            matrix=frame.corr(method=method)
            for a in COMPONENTS:
                for b in COMPONENTS:corr.append({'objetivo':target,'metodo':method,'a':a,'b':b,'correlacion':matrix.loc[a,b]})
    weight_rows=[]
    for name,w in weights.items():
        for component,value in w.items():weight_rows.append({'id':name,'componente':component,'peso':value,'columna_original':COMPONENTS[component][1]})
    folds_table=pd.DataFrame([{'id':name,**r} for name,(_,fs) in cache.items() for r in fs])
    all_metrics=pd.DataFrame([{'id':name,'n_modelos':len(weights[name]) if name in weights else 2,
        **m,'delta_auc_vs_maximo':contrast(cache,name,PRIMARY)[0]['delta_auc_cv'],
        'folds_mejora_maximo':contrast(cache,name,PRIMARY)[0]['folds_mejora']}
        for name,(m,_) in cache.items()])
    tables={'comparacion_general':rank_h,'metricas_ranking_arboles':rank_t,'metricas_todas_configuraciones':all_metrics,
        'metricas_por_fold':folds_table,'metricas_contrastes':pd.DataFrame(contrasts),'metricas_deltas_por_fold':pd.DataFrame(delta_rows),
        'metricas_pesos_efectivos':pd.DataFrame(weight_rows),'metricas_correlaciones':pd.DataFrame(corr),
        'metricas_por_segmento':pd.DataFrame(segment_rows),'metricas_descomposicion_auc':pd.concat(dec_rows,ignore_index=True),
        'metricas_pares_auc':pd.concat(pair_rows,ignore_index=True)}
    out=PHASE/'00_resultados'/datetime.now(timezone.utc).strftime('MULTIBOOST_%Y%m%d_%H%M%S_%f');out.mkdir(parents=True)
    save_json(out/'configuraciones.json',config);save_json(out/'procedencia_oof.json',{'sources':sources,'origins':origins})
    for name,frame in tables.items():frame.to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    saved=pd.concat([data,pd.DataFrame(probs,index=data.index)],axis=1)
    saved.to_csv(out/'predicciones_oof.csv',index=False,float_format='%.17g')
    plots(out,rank_t,rank_h,tables,featured)
    for name,h in sources.items():assert digest(ROOT/name)==h,name
    manifest={'status':'complete','rows':117043,'tree_count':19,'horizontal_count':76,'original_components':8,
        'new_model_fit_count':0,'models_loaded':False,'inference_performed':False,'features_reconstructed':False,
        'holdout_used':False,'kaggle_test_used':False,'weights_optimized':False,
        'independent_generalization_evaluation':False,'primary_reference':PRIMARY,'featured':featured,
        'reused_horizontal_configurations':9,'best_tree_observed':rank_t.iloc[0].id,'best_horizontal_observed':rank_h.iloc[0].id,
        'sources':sources,'code_hashes':source_codes(),'notebook_source_sha256':notebook_hash(),
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'versions':{n:version(n) for n in ['numpy','pandas','scikit-learn','matplotlib']},
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}}
    save_json(out/'manifiesto.json',manifest);verify(out);return out


def plots(out,trees,horizontal,tables,featured):
    folder=out/'graficos';folder.mkdir()
    def finish(fig,name):fig.tight_layout();fig.savefig(folder/name,dpi=140,bbox_inches='tight');plt.close(fig)
    cor=tables['metricas_correlaciones'];fig,axes=plt.subplots(2,2,figsize=(13,11))
    for ax,(target,method) in zip(axes.flat,[(a,b) for a in ['probabilidades','residuos'] for b in ['pearson','spearman']]):
        grid=cor.loc[cor.objetivo.eq(target)&cor.metodo.eq(method)].pivot(index='a',columns='b',values='correlacion').reindex(index=COMPONENTS,columns=COMPONENTS)
        im=ax.imshow(grid,vmin=-1,vmax=1,cmap='RdBu');ax.set_title(target+' · '+method);ax.set_xticks(range(8),COMPONENTS);ax.set_yticks(range(8),COMPONENTS)
        for i in range(8):
            for j in range(8):ax.text(j,i,f'{grid.iloc[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if abs(grid.iloc[i,j])>.6 else 'black')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7);fig.subplots_adjust(wspace=.3,hspace=.3);fig.savefig(folder/'01_correlaciones.png',dpi=140,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,8));rows=trees.sort_values('auc_cv_media');ax.barh(rows.id,rows.auc_cv_media);ax.set_xlim(rows.auc_cv_media.min()-.0002,rows.auc_cv_media.max()+.0001);ax.set_xlabel('AUC CV medio');finish(fig,'02_ranking_arboles.png')
    grid=horizontal.pivot(index='tree',columns='neural',values='auc_cv_media');fig,ax=plt.subplots(figsize=(11,10));im=ax.imshow(grid,aspect='auto',cmap='viridis');ax.set_xticks(range(4),grid.columns);ax.set_yticks(range(len(grid)),grid.index)
    for i in range(len(grid)):
        for j in range(4):ax.text(j,i,f'{grid.iloc[i,j]:.6f}',ha='center',va='center',fontsize=8,bbox={'facecolor':'white','alpha':.6,'edgecolor':'none'})
    fig.colorbar(im,ax=ax);finish(fig,'03_heatmap_horizontales.png')
    contrasts=tables['metricas_contrastes'];groups=['mejor_componente','aporte_neuronal','cat_misma_red','aporte_L1_a_CAT_XGB_horizontal','promedio_cat_en_horizontal','promedio_redes_en_horizontal']
    fig,ax=plt.subplots(figsize=(13,6))
    for j,g in enumerate(groups):
        values=contrasts.loc[contrasts.contraste.eq(g),'delta_auc_cv'].to_numpy();ax.scatter(np.full(len(values),j),values,s=12,alpha=.6)
    ax.axhline(0,color='gray');ax.set_xticks(range(len(groups)),groups,rotation=25,ha='right',fontsize=8);ax.set_ylabel('Delta AUC CV; cada punto es un contraste congelado');finish(fig,'04_aportes_incrementales.png')
    fig,ax=plt.subplots(figsize=(12,6))
    for name in [*horizontal.head(3).id,PRIMARY]:
        f=tables['metricas_por_fold'].loc[lambda d:d.id.eq(name)].sort_values('fold');ax.plot(f.fold,f.roc_auc,marker='o',label=name)
    ax.legend(fontsize=7);ax.set(xlabel='Fold histórico',ylabel='AUC externo');finish(fig,'05_finalistas_folds.png')
    names=list(dict.fromkeys([*horizontal.head(3).id,*trees.head(1).id]));s=tables['metricas_por_segmento'];groups=['Nuevos','Medios','Antiguos','EDAD=80','Otras edades','Pico llamadas anteriores','Fuera del pico'];grid=s.loc[s.id.isin(names)].pivot(index='segmento',columns='id',values='delta_auc_vs_maximo').reindex(groups)
    fig,ax=plt.subplots(figsize=(14,7));v=max(float(np.nanmax(np.abs(grid.to_numpy()))),1e-6);im=ax.imshow(grid,aspect='auto',cmap='RdBu',vmin=-v,vmax=v);ax.set_yticks(range(len(grid)),grid.index);ax.set_xticks(range(len(grid.columns)),grid.columns,rotation=25,ha='right',fontsize=8)
    for i in range(len(grid)):
        for j in range(len(grid.columns)):ax.text(j,i,f'{grid.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8)
    ax.set_title('Delta AUC OOF por población frente al máximo histórico');fig.colorbar(im,ax=ax);finish(fig,'06_poblaciones.png')


def verify(out):
    """Auditoría independiente de pesos, fórmulas, métricas y deltas; nunca carga modelos."""
    out=Path(out);m=load_json(out/'manifiesto.json')
    assert m['status']=='complete' and m['tree_count']==19 and m['horizontal_count']==76
    assert m['new_model_fit_count']==0 and not m['models_loaded'] and not m['inference_performed']
    for name,h in {**m['sources'],**m['code_hashes']}.items():assert digest(ROOT/name)==h,name
    for name,h in m['artifact_hashes'].items():assert digest(out/name)==h,name
    assert notebook_hash()==m['notebook_source_sha256']
    data,p0,_,_,sources=load_inputs();assert sources==m['sources']
    saved=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    for col in [*META,'pico']:np.testing.assert_array_equal(saved[col],data[col])
    for name,p in p0.items():np.testing.assert_array_equal(saved[name],p)
    config=load_json(out/'configuraciones.json');atomic,trees,horizontal=specifications()
    assert config['trees']==trees and config['horizontal']==horizontal
    specs=[{'id':k,'weights':{a:float(v) for a,v in w.items()}} for k,w in atomic.items()]+trees+horizontal
    weight_table=pd.read_csv(out/'metricas_pesos_efectivos.csv');assert len(weight_table)==sum(len(s['weights']) for s in specs)
    bases=np.column_stack([saved[k].to_numpy() for k in COMPONENTS]);keys=list(COMPONENTS)
    for spec in specs:
        weights=spec['weights'];coeff=np.array([weights.get(k,0.) for k in keys],dtype=np.float64)
        assert (coeff>=0).all() and np.isclose(coeff.sum(),1,atol=1e-15,rtol=0)
        # Producto matricial independiente de la suma usada para construir las mezclas.
        np.testing.assert_allclose(bases@coeff,saved[spec['id']],atol=1e-15,rtol=0)
        w=weight_table.loc[weight_table.id.eq(spec['id'])].set_index('componente').peso.to_dict()
        assert set(w)==set(weights)
        for k,v in w.items():assert np.isclose(v,weights[k],atol=1e-15,rtol=0)
    for tree in trees:
        expected=1/len(tree['groups'])
        if tree['cat']=='C4':assert np.isclose(sum(tree['weights'].get(k,0) for k in ['C1','C2','C3']),expected,atol=1e-15)
    metrics=pd.read_csv(out/'metricas_todas_configuraciones.csv').set_index('id');fold_table=pd.read_csv(out/'metricas_por_fold.csv')
    y=saved.RECARGA.to_numpy();evaluated={}
    for name,row in metrics.iterrows():
        p=saved[name].to_numpy();assert p.dtype==np.float64 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        aucs=np.array([roc_auc_score(y[saved.fold.eq(f)],p[saved.fold.eq(f)]) for f in range(1,6)])
        expected={'auc_cv_media':aucs.mean(),'auc_cv_std':aucs.std(ddof=1),'auc_cv_min':aucs.min(),
            'auc_cv_max':aucs.max(),'auc_oof_agrupado':roc_auc_score(y,p),'log_loss_oof':log_loss(y,p),'brier_oof':brier_score_loss(y,p)}
        for k,v in expected.items():assert np.isclose(row[k],v,atol=1e-12,rtol=0),(name,k)
        fs=fold_table.loc[fold_table.id.eq(name)].sort_values('fold');assert fs.fold.tolist()==[1,2,3,4,5]
        np.testing.assert_allclose(fs.roc_auc,aucs,atol=1e-12,rtol=0)
        for f in range(1,6):
            ix=saved.fold.eq(f);r=fs.loc[fs.fold.eq(f)].iloc[0]
            assert np.isclose(r.log_loss,log_loss(y[ix],p[ix]),atol=1e-12,rtol=0)
            assert np.isclose(r.brier_score,brier_score_loss(y[ix],p[ix]),atol=1e-12,rtol=0)
        evaluated[name]=aucs
    for row in pd.read_csv(out/'metricas_contrastes.csv').itertuples():
        d=evaluated[row.id]-evaluated[row.referencia]
        assert np.isclose(d.mean(),row.delta_auc_cv,atol=1e-12,rtol=0) and int((d>0).sum())==row.folds_mejora
    assert len(pd.read_csv(out/'comparacion_general.csv'))==76 and len(pd.read_csv(out/'metricas_ranking_arboles.csv'))==19
    return {'estado':'PASS','arboles':19,'horizontales':76,'vectores_verificados':len(metrics),'modelos_entrenados':0,'modelos_cargados':0}


def get_or_run(run_id=None,new=False):
    if run_id:
        out=PHASE/'00_resultados'/run_id;assert out.resolve().parent==(PHASE/'00_resultados').resolve()
    else:
        previous=sorted((PHASE/'00_resultados').glob('MULTIBOOST_*/manifiesto.json'))
        out=previous[-1].parent if previous and not new else None
    if out is None:out=run()
    else:verify(out)
    return out
