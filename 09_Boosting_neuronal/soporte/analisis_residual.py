"""Evaluación de artefactos residuales persistidos; no ajusta modelos ni nuevas variantes."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from boosting_residual import ROOT, PHASE, CONFIG, load_data, model_name, inputs, probabilities, rel
from benchmark_mlp import digest, save_json, load_json
from aporte_mlp_s import simple_metrics
from analisis_mlp import masks
sys.path.insert(0,str(ROOT/'05_Evaluacion_errores_SUB_001'))
from metricas_oof import metricas_segmento, calcular_informes

ADOPTION_RULE={'minimum_auc_gain_vs_horizontal':.00001,'minimum_folds_win':4,
               'require_log_loss_not_worse':True,'require_brier_not_worse':True}


def specs():
    return ([{'modelo':name,'arquitectura':'referencia','eta':np.nan} for name in ['XGBP_06','MLP_S','HORIZONTAL_85_15']]
            +[{'modelo':model_name(a,e),'arquitectura':a,'eta':e} for a in CONFIG['architectures'] for e in CONFIG['eta_evaluation']])


def make_plots(out,summary,folds,history,corrections,segments,selection):
    folder=out/'graficos';folder.mkdir(exist_ok=True)
    def finish(fig,filename):
        fig.tight_layout();fig.savefig(folder/filename,dpi=135,bbox_inches='tight');plt.close(fig)
    architectures=list(CONFIG['architectures'])
    fig,axes=plt.subplots(3,5,figsize=(19,10))
    training=pd.read_csv(out/'metricas_entrenamiento.csv')
    for i,a in enumerate(architectures):
        for j,fold in enumerate(range(1,6)):
            ax=axes[i,j];h=history.loc[history.modelo.eq(a)&history.fold.eq(fold)&history.etapa.eq('seleccion_interna')]
            epoch=training.loc[training.modelo.eq(a)&training.fold.eq(fold),'epocas_seleccionadas'].iloc[0]
            ax.plot(h.epoca,h.loss_ajuste_eval,label='Ajuste interno')
            ax.plot(h.epoca,h.loss_validacion_interna,label='Validación interna')
            ax.axvline(epoch,color='gray',linestyle=':',label='Época elegida')
            ax.set(title=f'{a} · fold {fold}',xlabel='Época',ylabel='BCE combinada')
    axes[0,0].legend(fontsize=6);finish(fig,'01_convergencia_residual.png')
    fig,ax=plt.subplots(figsize=(10,5));index=summary.set_index('modelo')
    for a in architectures:
        group=summary.loc[summary.arquitectura.eq(a)].sort_values('eta')
        ax.plot(group.eta,group.auc_cv_media,marker='o',label=a)
    ax.axhline(index.loc['XGBP_06','auc_cv_media'],color='gray',linestyle='--',label='XGBP_06')
    ax.axhline(index.loc['HORIZONTAL_85_15','auc_cv_media'],color='black',linestyle=':',label='Horizontal 85/15')
    ax.set(xlabel='Eta de inferencia; entrenamiento con eta=1',ylabel='ROC AUC CV medio',xticks=CONFIG['eta_evaluation'],title='Intensidad de la corrección; mismos modelos por arquitectura')
    ax.legend(fontsize=8);finish(fig,'02_auc_vs_eta.png')
    best_by_arch=summary.loc[summary.arquitectura.ne('referencia')].sort_values(['auc_cv_media','log_loss_oof'],ascending=[False,True]).groupby('arquitectura',sort=False).head(1)
    selected=['XGBP_06','MLP_S','HORIZONTAL_85_15',*best_by_arch.modelo.tolist()]
    part=index.loc[selected];fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ax,metric,title in zip(axes,['auc_cv_media','log_loss_oof','brier_oof'],['AUC CV: mayor es mejor','Log loss OOF: menor es mejor','Brier OOF: menor es mejor']):
        ax.scatter(part[metric],range(len(part)))
        ax.axvline(index.loc['HORIZONTAL_85_15',metric],color='gray',linestyle='--')
        ax.set_yticks(range(len(part)),part.index,fontsize=7);ax.invert_yaxis();ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.6f'));ax.tick_params(axis='x',labelsize=8)
    finish(fig,'03_comparacion_horizontal.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,a in zip(axes,architectures):
        for target in [0,1]:
            value=corrections.loc[corrections.RECARGA.eq(target),a].to_numpy()
            ax.hist(value,bins=60,density=True,alpha=.5,label=f'RECARGA={target}')
        ax.axvline(0,color='gray',linestyle=':');ax.set(title=a,xlabel='Corrección cruda en logits',ylabel='Densidad por clase');ax.legend(fontsize=7)
    finish(fig,'04_distribucion_correcciones.png')
    labels=best_by_arch.modelo.tolist()
    pivot=segments.loc[segments.modelo.isin(labels)&segments.segmento.ne('General')].pivot(index='segmento',columns='modelo',values='delta_auc_vs_horizontal')
    fig,ax=plt.subplots(figsize=(11,8));limit=max(float(np.nanmax(np.abs(pivot.to_numpy()))),1e-8)
    im=ax.imshow(pivot.to_numpy(),cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=20,ha='right',fontsize=8);ax.set_yticks(range(len(pivot)),pivot.index)
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):ax.text(j,i,f'{pivot.iloc[i,j]:+.5f}',ha='center',va='center',fontsize=8)
    ax.set_title('Mejor eta observado por arquitectura: delta AUC frente al horizontal')
    fig.colorbar(im,ax=ax,label='Delta AUC dentro del mismo grupo');finish(fig,'05_poblaciones.png')


def analyze(out):
    out=Path(out).resolve();training_manifest=load_json(out/'manifiesto_entrenamiento.json')
    assert training_manifest['booster_fits']==40 and training_manifest['neural_outer_refits']==15
    for p,h in training_manifest['sources'].items():assert digest(ROOT/p)==h,p
    for p,h in training_manifest['artifact_hashes'].items():assert digest(out/p)==h,p
    data=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    corrections=pd.read_csv(out/'correcciones_oof.csv',float_precision='round_trip')
    training=pd.read_csv(out/'metricas_entrenamiento.csv');history=pd.read_csv(out/'historiales_entrenamiento.csv')
    y=data.RECARGA.to_numpy();base=data.XGBP_06.to_numpy();horizontal=data.HORIZONTAL_85_15.to_numpy()
    assert len(data)==117043 and data.ID.is_unique and set(data.fold)=={1,2,3,4,5}
    records,summary_records=[],[]
    for spec in specs():
        p=data[spec['modelo']].to_numpy();assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
        fold_records=[]
        for fold in range(1,6):
            ix=data.fold.eq(fold).to_numpy();current=simple_metrics(y[ix],p[ix]);b=simple_metrics(y[ix],base[ix]);h=simple_metrics(y[ix],horizontal[ix])
            fold_records.append({**spec,'fold':fold,'n':int(ix.sum()),**current,
                'delta_auc_vs_xgb':current['roc_auc']-b['roc_auc'],'delta_auc_vs_horizontal':current['roc_auc']-h['roc_auc'],
                'delta_log_loss_vs_horizontal':current['log_loss']-h['log_loss'],
                'delta_brier_vs_horizontal':current['brier_score']-h['brier_score']})
        records.extend(fold_records);f=pd.DataFrame(fold_records);overall=simple_metrics(y,p)
        neural=training.loc[training.modelo.eq(spec['arquitectura'])]
        summary_records.append({**spec,'auc_cv_media':float(f.roc_auc.mean()),'auc_cv_std':float(f.roc_auc.std(ddof=1)),
            'auc_cv_min':float(f.roc_auc.min()),'auc_cv_max':float(f.roc_auc.max()),'auc_oof':overall['roc_auc'],
            'log_loss_oof':overall['log_loss'],'brier_oof':overall['brier_score'],
            'log_loss_cv_media':float(f.log_loss.mean()),'brier_cv_media':float(f.brier_score.mean()),
            'delta_auc_cv_vs_xgb':float(f.delta_auc_vs_xgb.mean()),'delta_auc_cv_vs_horizontal':float(f.delta_auc_vs_horizontal.mean()),
            'folds_mejora_xgb':int(f.delta_auc_vs_xgb.gt(0).sum()),'folds_mejora_horizontal':int(f.delta_auc_vs_horizontal.gt(0).sum()),
            'segundos_seleccion_neuronal':float(neural.segundos_seleccion.sum()),
            'segundos_reajuste_neuronal':float(neural.segundos_reajuste.sum()),'segundos_prediccion':float(neural.segundos_prediccion.sum()),
            'epocas_por_fold':','.join(neural.sort_values('fold').epocas_seleccionadas.astype(int).astype(str))})
    summary,folds=pd.DataFrame(summary_records),pd.DataFrame(records)
    baseline=summary.set_index('modelo').loc['HORIZONTAL_85_15']
    residuals=summary.loc[summary.arquitectura.ne('referencia')].copy()
    residuals['eligible']=(residuals.delta_auc_cv_vs_horizontal.gt(ADOPTION_RULE['minimum_auc_gain_vs_horizontal'])
        &residuals.folds_mejora_horizontal.ge(ADOPTION_RULE['minimum_folds_win'])
        &residuals.log_loss_oof.le(baseline.log_loss_oof)&residuals.brier_oof.le(baseline.brier_oof))
    ranking=residuals.sort_values(['auc_cv_media','log_loss_oof','brier_oof','eta','modelo'],ascending=[False,True,True,True,True])
    eligible=ranking.loc[ranking.eligible]
    selection={'best_observed_residual':ranking.iloc[0].modelo,'eligible_candidates':eligible.modelo.tolist(),
        'recommended_baseline':eligible.iloc[0].modelo if len(eligible) else 'HORIZONTAL_85_15',
        'keep_horizontal':eligible.empty,'rule':ADOPTION_RULE,'independent_generalization_estimate':False}
    summary['eligible']=summary.modelo.map(residuals.set_index('modelo').eligible).fillna(False).astype(bool)
    summary.to_csv(out/'comparacion_general.csv',index=False);folds.to_csv(out/'metricas_por_fold.csv',index=False)
    segment_records,segment_folds,decompositions=[],[],[]
    for spec in specs():
        p=data[spec['modelo']].to_numpy();diagnostic=data[['RECARGA','EDAD','ANTIG','fold']].copy();diagnostic['probabilidad']=p
        for segment,mask in masks(data).items():
            metrics=metricas_segmento(diagnostic.loc[mask],segment)
            b=simple_metrics(y[mask],base[mask]);h=simple_metrics(y[mask],horizontal[mask])
            segment_records.append({**spec,**metrics,'delta_auc_vs_xgb':metrics['roc_auc']-b['roc_auc'],
                'delta_auc_vs_horizontal':metrics['roc_auc']-h['roc_auc'],
                'delta_log_loss_vs_horizontal':metrics['log_loss']-h['log_loss'],
                'delta_brier_vs_horizontal':metrics['brier_score']-h['brier_score']})
            for fold in range(1,6):
                ix=mask&data.fold.eq(fold).to_numpy();m=simple_metrics(y[ix],p[ix]);h=simple_metrics(y[ix],horizontal[ix])
                segment_folds.append({**spec,'segmento':segment,'fold':fold,'n':int(ix.sum()),**m,
                    'delta_auc_vs_horizontal':m['roc_auc']-h['roc_auc']})
        decomp=calcular_informes(diagnostic)['descomposicion_auc'];decomp['modelo']=spec['modelo'];decompositions.append(decomp)
    segments=pd.DataFrame(segment_records);segments.to_csv(out/'metricas_por_segmento.csv',index=False)
    pd.DataFrame(segment_folds).to_csv(out/'metricas_segmentos_por_fold.csv',index=False)
    pd.concat(decompositions,ignore_index=True).to_csv(out/'metricas_descomposicion_auc.csv',index=False)
    magnitude=[]
    for a in CONFIG['architectures']:
        for fold in [0,1,2,3,4,5]:
            ix=np.ones(len(data),dtype=bool) if fold==0 else data.fold.eq(fold).to_numpy()
            raw=corrections.loc[ix,a].to_numpy()
            for eta in CONFIG['eta_evaluation']:
                correction=eta*raw;p=data.loc[ix,model_name(a,eta)].to_numpy()
                magnitude.append({'arquitectura':a,'fold':fold,'eta':eta,'n':int(ix.sum()),
                    'mean_logit_correction':float(np.mean(correction)),'std_logit_correction':float(np.std(correction)),
                    'p01':float(np.quantile(correction,.01)),'median':float(np.median(correction)),
                    'p99':float(np.quantile(correction,.99)),'mean_absolute_correction':float(np.mean(np.abs(correction))),
                    'max_absolute_correction':float(np.max(np.abs(correction))),
                    'fraction_negative':float(np.mean(correction<0)),'fraction_zero':float(np.mean(correction==0)),
                    'mean_absolute_probability_change':float(np.mean(np.abs(p-base[ix])))})
    pd.DataFrame(magnitude).to_csv(out/'metricas_magnitud_correcciones.csv',index=False)
    make_plots(out,summary,folds,history,corrections,segments,selection)
    manifest={'run_id':out.name,'analyzed_at_utc':datetime.now(timezone.utc).isoformat(),
        'training_manifest_sha256':digest(out/'manifiesto_entrenamiento.json'),'selection':selection,
        'configuration_count':len(summary),'model_fit_count_during_analysis':0,
        'eta_inference_uses_same_trained_network':True,'training_eta':1.,'selection_on_reused_external_oof':True,
        'training_booster_fit_seconds':float(pd.read_csv(out/'metricas_procedencia_boosters.csv').segundos_ajuste.sum()),
        'code_hashes':{rel(p):digest(p) for p in (PHASE/'soporte').glob('*.py')},
        'artifact_hashes':{p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file() and p.name!='manifiesto_analisis.json'}}
    save_json(out/'manifiesto_analisis.json',manifest)
    print(summary.sort_values('auc_cv_media',ascending=False)[['modelo','auc_cv_media','delta_auc_cv_vs_xgb','delta_auc_cv_vs_horizontal','log_loss_oof','brier_oof']].to_string(index=False),flush=True)
    return selection


def verify(out):
    out=Path(out);train_manifest=load_json(out/'manifiesto_entrenamiento.json');analysis=load_json(out/'manifiesto_analisis.json')
    assert digest(out/'manifiesto_entrenamiento.json')==analysis['training_manifest_sha256']
    for p,h in train_manifest['sources'].items():assert digest(ROOT/p)==h,p
    for p,h in analysis['artifact_hashes'].items():assert digest(out/p)==h,p
    for p,h in analysis['code_hashes'].items():assert digest(ROOT/p)==h,p
    data,features,assignment,outer,selector,references,_,_=load_data()
    saved=pd.read_csv(out/'predicciones_oof.csv',float_precision='round_trip')
    for column in ['ID','RECARGA','EDAD','ANTIG']:np.testing.assert_array_equal(saved[column],data[column])
    np.testing.assert_array_equal(saved.fold,assignment)
    np.testing.assert_array_equal(saved.row_index,np.arange(len(data)))
    for label,p in references.items():np.testing.assert_array_equal(saved[label],p)
    config=load_json(out/'configuracion.json')
    for k,v in CONFIG.items():assert config[k]==v,k
    provenance=pd.read_csv(out/'metricas_procedencia_boosters.csv');assert len(provenance)==40
    training=pd.read_csv(out/'metricas_entrenamiento.csv');assert len(training)==15
    history=pd.read_csv(out/'historiales_entrenamiento.csv')
    reload=pd.read_csv(out/'metricas_reproduccion.csv');assert len(reload)==75
    assert reload.max_abs_difference.max()<=CONFIG['hybrid_reload_atol']
    with np.load(out/'particiones.npz',allow_pickle=False) as indices:
        for fold,(T,V) in enumerate(outer,1):
            A,B=selector[fold]
            for label,expected in [('train',T),('valid',V),('selector_train',A),('selector_valid',B)]:
                np.testing.assert_array_equal(indices[f'outer_{fold}_{label}'],expected)
            rows=provenance.loc[provenance.outer_fold.eq(fold)]
            for row in rows.itertuples():
                fit,valid=indices[row.train_index_key],indices[row.valid_index_key]
                assert not np.intersect1d(fit,valid).size and not np.intersect1d(fit,V).size
                assert set(fit).issubset(T)
                if row.etapa.startswith('selector'):
                    assert set(fit).issubset(A) and not np.intersect1d(fit,B).size
                assert len(fit)==row.n_train and len(valid)==row.n_valid
            for stage,eligible in [('outer_cf',T),('selector_cf',A)]:
                rows_cf=rows.loc[rows.etapa.eq(stage)];assert len(rows_cf)==3
                np.testing.assert_array_equal(np.sort(np.concatenate([indices[k] for k in rows_cf.valid_index_key])),np.sort(eligible))
            with np.load(out/f'offsets_outer_{fold}.npz',allow_pickle=False) as offsets:
                for a,spec in CONFIG['architectures'].items():
                    folder=out/'modelos'/a/f'fold_{fold}'
                    record=training.loc[training.modelo.eq(a)&training.fold.eq(fold)].iloc[0]
                    h=history.loc[history.modelo.eq(a)&history.fold.eq(fold)&history.etapa.eq('seleccion_interna')]
                    assert int(h.loc[h.loss_validacion_interna.idxmin(),'epoca'])==record.epocas_seleccionadas
                    for path,ix,margin in [('preprocesador_interno.joblib',A,offsets['mA']),('preprocesador.joblib',T,offsets['mT'])]:
                        pipeline=joblib.load(folder/path);scaler=pipeline.named_steps['standardscaler']
                        raw=inputs(data[features].iloc[ix].to_numpy(dtype=np.float64),margin,spec['include_logit'])
                        assert scaler.n_samples_seen_==len(ix)
                        np.testing.assert_allclose(scaler.mean_,np.mean(raw,axis=0),rtol=1e-12,atol=1e-8)
    summary=pd.read_csv(out/'comparacion_general.csv').set_index('modelo');folds=pd.read_csv(out/'metricas_por_fold.csv')
    for spec in specs():
        p=saved[spec['modelo']].to_numpy()
        for fold in range(1,6):
            ix=assignment==fold;row=folds.loc[folds.modelo.eq(spec['modelo'])&folds.fold.eq(fold)].iloc[0]
            assert np.isclose(roc_auc_score(data.RECARGA[ix],p[ix]),row.roc_auc,atol=1e-12,rtol=0)
        assert np.isclose(simple_metrics(data.RECARGA.to_numpy(),p)['log_loss'],summary.loc[spec['modelo'],'log_loss_oof'],atol=1e-12,rtol=0)
    return {'status':'passed','rows':len(saved),'booster_fits':40,'neural_selection_fits':15,'neural_refits':15,
        'outer_validation_excluded_from_all_new_training':True,'early_stopping_validation_excluded_from_selector_boosters':True,
        'scalers_isolated':True,'crossfit_coverage_exactly_once':True,'recorded_reload_checks':75,
        'max_reload_difference':float(reload.max_abs_difference.max()),'new_training_performed_by_verifier':False,
        'holdout_or_kaggle_used':False,'historical_hyperparameter_selection_bias_removed':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--verificar',action='store_true');args=parser.parse_args()
    if args.verificar:print(verify(args.run))
    else:print(analyze(args.run))
