"""Post-review, fold-contained discovery/repair. Local public-source analysis only.

This finite generator is an explicit revised implementation, not a claim that
the historical notebook automatically extracted its manually listed rules.
"""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='4'
import argparse, ast, hashlib, itertools, json, sys, time, types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.model_selection import StratifiedGroupKFold,GroupShuffleSplit
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score,roc_curve
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parents[1]/'Experiments/Independent_Discovery_v2'
for folder in (OUT,OUT/'local_predictions',OUT/'checkpoints'):folder.mkdir(parents=True,exist_ok=True)
SEED=20261210
MODELS=['Logistic Regression','Random Forest','XGBoost','LightGBM']
CONFIGS=[(0.,0)]+[(l,k) for l in (.5,1.,2.) for k in (3,5)]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(path,x):path.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def helpers():
    src=Path(__file__).with_name('model_helpers.py')
    tree=ast.parse(src.read_text(encoding='utf-8-sig'))
    # Load only audited pure feature/model helpers, avoiding original global side effects.
    keep={'binary','kaggle_transport','profile_groups','model_factory'}
    mod=types.ModuleType('helpers');mod.__file__=str(src)
    imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    funs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in keep]
    feats=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='FEATURES' for t in n.targets))
    exec(compile(ast.Module(body=imports+[feats]+funs,type_ignores=[]),str(src),'exec'),mod.__dict__)
    return mod
H=helpers()
def fit(model,X,y,target,seed,w=None):
    m=H.model_factory(model,seed)
    if model!='Logistic Regression':m.set_params(model__n_jobs=4)
    with threadpool_limits(limits=4):
        m.fit(X,y,**({} if w is None else {'model__sample_weight':w}))
        return np.clip(m.predict_proba(target)[:,1],1e-6,1-1e-6)
def oof(model,X,y,g,seed):
    out=np.full(len(y),np.nan)
    for j,(tr,te) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=seed).split(X,y,g)):
        assert not np.intersect1d(g[tr],g[te]).size
        out[te]=fit(model,X.iloc[tr],y[tr],X.iloc[te],seed+j)
    assert np.isfinite(out).all()
    return out
def read_data():
    d=pd.read_csv(ROOT/'basic_slice_prem/Data/Raw/triage_cleaned_working.csv',low_memory=False)
    X=H.kaggle_transport(d); y=d.y.to_numpy(int);g=H.profile_groups(X)
    assert set(y)=={0,1} and len(y)==204247
    return d,X,y,g
def atom_frame(d):
    a={}; descriptors={}
    def add(label,col,op,t,values):a[label]=np.asarray(values,bool);descriptors[label]=(col,op,t)
    for c in ['abdominal_pain','chest_pain','back_pain','headache','unclassified','ckd','dm','htn','chd','pneumonia','cough']:
        add(c,c,'eq',1,d[c].eq(1))
    for c in ['hr_missing','pulse_rate_missing','bp_systolic_missing','bp_diastole_missing','respiratory_missing','temperature_missing','spo2_missing','arrival_mode_missing']:
        add(c,c,'eq',1,d[c].eq(1))
    temp=(pd.to_numeric(d.temperature,errors='coerce')-32)*5/9
    for label,col,op,t,values in [
        ('tachycardia','heart_rate_final','gt',100,d.heart_rate_final.gt(100)),
        ('tachypnea','respiratory','gt',20,d.respiratory.gt(20)),
        ('hypoxia','spo2','lt',95,d.spo2.lt(95)),
        ('hypotension','bp_systolic','lt',90,d.bp_systolic.lt(90)),
        ('fever_celsius','temperature_c','ge',38,temp.ge(38)),
        ('hypothermia_celsius','temperature_c','lt',36,temp.lt(36)),
        ('vitals_missing_ge2','vitals_missing_count','ge',2,d.vitals_missing_count.ge(2)),
        ('vitals_missing_ge3','vitals_missing_count','ge',3,d.vitals_missing_count.ge(3))]:
        add(label,col,op,t,values)
    return a,descriptors
def library(d):
    a,desc=atom_frame(d)
    ids=[(s,) for s in sorted(a)]
    ids += [(s,t) for s,t in itertools.combinations(sorted(a),2) if desc[s][0]!=desc[t][0]]
    masks=np.column_stack([np.logical_and.reduce([a[s] for s in pair]) for pair in ids])
    # Names are metadata; canonical predicate identity is the sorted tuple.
    clinical_single={'abdominal_pain','chest_pain','back_pain','headache','ckd','dm','htn','chd','pneumonia','cough',
                     'tachycardia','tachypnea','hypoxia','hypotension','fever_celsius','hypothermia_celsius'}
    clinical_pairs={tuple(sorted(p)) for p in [('abdominal_pain','hr_missing'),('ckd','spo2_missing'),('unclassified','vitals_missing_ge3')]}
    clinical=np.array([(len(p)==1 and p[0] in clinical_single) or p in clinical_pairs for p in ids])
    assert len(ids)==len(set(ids))
    return ids,masks,clinical,desc
def diagnostics(y,p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.column_stack((-(y*np.log(p)+(1-y)*np.log(1-p)),((y==1)&(p<.5)).astype(float),
           (((y==1)&(p<.2))|((y==0)&(p>.8))).astype(float)))
def stat(y,p,M):
    n=M.sum(axis=0); safe=np.maximum(n,1)
    sig=diagnostics(y,p);events=np.zeros(M.shape[1]);means=np.zeros((M.shape[1],3));tp=np.zeros(M.shape[1])
    # Bound peak memory: never materialise the full encounter-by-rule float matrix.
    for j in range(0,M.shape[1],16):
        block=M[:,j:j+16].astype(np.float32)
        events[j:j+16]=y@block
        means[j:j+16]=(block.T@sig)/safe[j:j+16,None]
        tp[j:j+16]=((y==1)&(p>=.5))@block
    lifts=means-sig.mean(axis=0)
    recall=np.divide(tp,events,out=np.zeros_like(tp),where=events>0)
    overall_recall=((y==1)&(p>=.5)).sum()/max(y.sum(),1)
    return {'n':n,'events':events,'lifts':lifts,'harm':lifts.sum(axis=1),'recall_gap':recall-overall_recall}
def rank(y,p,M,clinical,qualification=None,scale='original',support=.005):
    s=stat(y,p,M);l=s['lifts'];enriched=(l[:,0]>.02)|(l[:,1]>.02)|(l[:,2]>.01)|(s['recall_gap']<-.03)
    ok=(s['n']>=np.ceil(support*len(y)))&(s['events']>=10)&((s['n']-s['events'])>=1)&(s['harm']>0)&(clinical|enriched)
    if qualification is not None:ok &= qualification
    scoreharm=s['harm'].copy()
    if scale=='standardised':scoreharm=(l/np.maximum(diagnostics(y,p).std(axis=0),1e-8)).sum(axis=1)
    elif scale.startswith('omit'):scoreharm=np.delete(l,int(scale[-1]),axis=1).sum(axis=1)
    ok &= scoreharm>0
    hn=np.maximum(scoreharm,0)/max(np.max(scoreharm[ok]) if ok.any() else 0,1e-12)
    sn=s['n']/max(np.max(s['n'][ok]) if ok.any() else 0,1)
    dual=clinical&enriched
    score=.6*hn+.3*dual+.1*sn
    order=np.flatnonzero(ok);order=order[np.argsort(-score[order],kind='stable')]
    return order,s,hn,enriched,dual,score
def diverse(order,M,k):
    out=[]
    for j in order:
        if all(np.logical_and(M[:,j],M[:,v]).sum()/max(np.logical_or(M[:,j],M[:,v]).sum(),1)<.5 for v in out):out.append(int(j))
        if len(out)==k:break
    return out
def weights(y,M,sel,hn,l):
    w=np.ones(len(y))
    for j in sel:w[(y==1)&M[:,j]]+=l*max(float(hn[j]),.1)
    return np.clip(w,1,5)
def threshold(y,p):
    f,t,ts=roc_curve(y,p);j=np.argmax(t-f);return float(ts[j]) if np.isfinite(ts[j]) else .5
def matched(y,p,target,kind):
    f,t,ts=roc_curve(y,p)
    objective=np.abs(t-target) if kind=='sensitivity' else np.abs((1-f)-target)
    valid=np.isfinite(ts);j=np.argmin(np.where(valid,objective,np.inf));return float(ts[j])
def metric(y,p,t,M=None,selected=()):
    sig=diagnostics(y,p);n=max(1,int(np.ceil(.1*len(y))))
    ap=[]
    if M is not None:
        for j in selected:
            m=M[:,j]
            if y[m].sum()>=10 and (len(y[m])-y[m].sum())>=1:ap.append(average_precision_score(y[m],p[m]))
    return {'AUPRC':float(average_precision_score(y,p)),'AUROC':float(roc_auc_score(y,p)),
            'Brier':float(brier_score_loss(y,p)),'CVaR10':float(np.sort(sig[:,0])[-n:].mean()),
            'Sensitivity':float(((y==1)&(p>=t)).sum()/y.sum()),
            'Specificity':float(((y==0)&(p<t)).sum()/(y==0).sum()),
            'selected_mean_AUPRC':float(np.mean(ap)) if ap else None,'selected_worst_AUPRC':float(np.min(ap)) if ap else None}
def run(model,folds):
    d,X,y,g=read_data();ids,M,clinical,desc=library(d)
    splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=SEED).split(X,y,g))
    protocol_hash=digest(Path(__file__).resolve().parents[1]/'experiment_protocol.json')
    code_hash=digest(Path(__file__))
    for fold in folds:
        tag=model.replace(' ','_')+f'_fold{fold}';done=OUT/'checkpoints'/f'{tag}.json'
        if done.exists():
            old=json.loads(done.read_text());assert old['protocol_sha256']==protocol_hash and old['code_sha256']==code_hash
            print('SKIP',tag,flush=True);continue
        start=time.time();tr,te=splits[fold-1]
        assert not np.intersect1d(g[tr],g[te]).size
        fi,vi=next(GroupShuffleSplit(1,test_size=.2,random_state=SEED+fold).split(X.iloc[tr],y[tr],g[tr]))
        a,b=tr[fi],tr[vi];assert not np.intersect1d(g[a],g[b]).size
        print('START',tag,'fit',len(a),'selection',len(b),'outer_test',len(te),'candidates',len(ids),flush=True)
        pa=oof(model,X.iloc[a].reset_index(drop=True),y[a],g[a],SEED+fold)
        pb=fit(model,X.iloc[a],y[a],X.iloc[b],SEED+fold)
        sa=stat(y[a],pa,M[a]);sb=stat(y[b],pb,M[b])
        la,lb=sa['lifts'],sb['lifts']
        persisted=(((la[:,0]>0)&(lb[:,0]>.02))|((la[:,1]>0)&(lb[:,1]>.02))|((la[:,2]>0)&(lb[:,2]>.01))|((sa['recall_gap']<0)&(sb['recall_gap']<-.03)))
        qualified=(sb['n']>=np.ceil(.003*len(b)))&(sb['events']>=10)&((sb['n']-sb['events'])>=1)&(sb['harm']>0)&persisted
        order,s,hn,enriched,dual,scores=rank(y[a],pa,M[a],clinical,qualified)
        selectedmax=diverse(order,M[a],5)
        t=threshold(y[a],pa)
        base=metric(y[b],pb,t,M[b],selectedmax)
        grids=[];pstore={(0.,0):pb}
        for lam,k in CONFIGS:
            selected=diverse(order,M[a],k) if k else []
            # The repair-strength scale is defined within the selected set.
            # Use that same denominator during validation and final refitting;
            # candidate-ranking normalisation (hn) remains a separate quantity.
            weight_intensity=np.zeros_like(hn)
            if selected:
                selected_harm=np.maximum(s['harm'][selected],0)
                weight_intensity[selected]=selected_harm/max(float(selected_harm.max()),1e-12)
            p=pb if lam==0 or not selected else fit(model,X.iloc[a],y[a],X.iloc[b],SEED+fold,weights(y[a],M[a],selected,weight_intensity,lam))
            pstore[(lam,k)]=p
            met=metric(y[b],p,t,M[b],selectedmax)
            sens=[((y[b][M[b,j]]==1)&(p[M[b,j]]>=t)).sum()/max(y[b][M[b,j]].sum(),1) for j in selectedmax]
            grids.append({'lambda':lam,'K':k,'selected':selected,'target_sensitivity':float(np.mean(sens)) if sens else -1,
                'eligible':met['AUPRC']>=base['AUPRC']-.005 and met['Brier']<=base['Brier']+.010,**met})
        eligible=[r for r in grids if r['lambda']>0 and r['eligible'] and r['selected']]
        choice=max(eligible,key=lambda r:(r['target_sensitivity'],r['AUPRC'],-r['Brier'])) if eligible else grids[0]
        sel=choice['selected'];lam=choice['lambda'];k=choice['K'];pv=pstore[(lam,k)]
        target=metric(y[b],pv,t)
        t_sens=matched(y[b],pb,target['Sensitivity'],'sensitivity');t_spec=matched(y[b],pb,target['Specificity'],'specificity')
        cal=LogisticRegression(C=1e6,solver='lbfgs').fit(logit(pb).reshape(-1,1),y[b])
        oof_full=oof(model,X.iloc[tr].reset_index(drop=True),y[tr],g[tr],SEED+fold)
        # Definitions, qualification and chosen configuration stay fixed; final intensity uses training OOF only.
        sf=stat(y[tr],oof_full,M[tr]);hf=np.maximum(sf['harm'],0);hf/=max(float(hf[sel].max()) if sel else 0,1e-12)
        p0=fit(model,X.iloc[tr],y[tr],X.iloc[te],SEED+fold)
        p1=p0.copy() if lam==0 or not sel else fit(model,X.iloc[tr],y[tr],X.iloc[te],SEED+fold,weights(y[tr],M[tr],sel,hf,lam))
        pc=cal.predict_proba(logit(p0).reshape(-1,1))[:,1]
        rows=[]
        for arm,p,th in [('ERM',p0,t),('BASiC_ASAP',p1,t),('ERM_matched_sensitivity',p0,t_sens),('ERM_matched_specificity',p0,t_spec),('ERM_recalibrated',pc,t)]:
            rows.append({'model':model,'outer_fold':fold,'arm':arm,'n':len(te),'events':int(y[te].sum()),'threshold':th,
                'lambda':lam,'K':k,**metric(y[te],p,th,M[te],selectedmax)})
        outer=stat(y[te],p0,M[te]);outrows=[]
        for j in order:
            outrows.append({'rule':' AND '.join(ids[j]),'clinical_reference':bool(clinical[j]),'error_enriched':bool(enriched[j]),'dual':bool(dual[j]),
                'rank_score':float(scores[j]),'discovery_n':int(s['n'][j]),'discovery_harm':float(s['harm'][j]),'selection_n':int(sb['n'][j]),
                'selection_harm':float(sb['harm'][j]),'outer_n':int(outer['n'][j]),'outer_events':int(outer['events'][j]),'outer_harm':float(outer['harm'][j]),
                'selected_for_repair':j in sel})
        sensitivities=[]
        for scale in ['original','standardised','omit0','omit1','omit2']:
            ro,*_=rank(y[a],pa,M[a],clinical,qualified,scale=scale)
            rs=diverse(ro,M[a],5);sensitivities.append({'scale':scale,'top5':[' AND '.join(ids[j]) for j in rs],
                'jaccard_vs_original':len(set(rs)&set(selectedmax))/max(len(set(rs)|set(selectedmax)),1)})
        w=weights(y[tr],M[tr],sel,hf,lam)
        payload={'model':model,'fold':fold,'protocol_sha256':protocol_hash,'code_sha256':code_hash,
            'candidate_count':len(ids),'qualification_count':len(order),'selected_rules':[' AND '.join(ids[j]) for j in sel],
            'fold_test_profile_overlap':0,'fit_selection_profile_overlap':0,'grid':grids,'metrics':rows,'discovered_rules':outrows,
            'score_sensitivity':sensitivities,'weight_summary':{'min':float(w.min()),'max':float(w.max()),'mean':float(w.mean()),
                'weighted_n':int((w>1).sum()),'at_cap_n':int((w==5).sum())},'elapsed_seconds':time.time()-start}
        dump(done,payload)
        np.savez_compressed(OUT/'local_predictions'/f'{tag}.npz',source_row=te,y=y[te],group=g[te],erm=p0,repair=p1,recalibrated=pc)
        print('DONE',tag,'eligible_rules',len(order),'selected',len(sel),'lambda',lam,'seconds',round(time.time()-start),flush=True)
        for row in rows:print(row['arm'],'AUPRC',round(row['AUPRC'],6),'Brier',round(row['Brier'],6),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,nargs='+',default=MODELS);p.add_argument('--folds',type=int,nargs='+',default=[1,2,3,4,5]);a=p.parse_args()
    for name in a.model:
        run(name,a.folds)
