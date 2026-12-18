"""Exploratory full refit stability analysis of the reference logistic model."""
import os,sys,time,json
from pathlib import Path
import independent_discovery as e
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
OUT=Path(__file__).resolve().parents[1]/'Experiments'/'Profile_refit'
OUT.mkdir(exist_ok=True)
model='Logistic Regression'
d,X,y,g=e.read_data()
ids,M,clinical,_=e.library(d)
groups,inv=np.unique(g,return_inverse=True)
A=csr_matrix(M,dtype=float)
names=[' AND '.join(i) for i in ids]
def stats(ix,p):
    B=A[ix].T
    yy=y[ix]
    h=e.diagnostics(yy,p)
    n,events,tp,l,f,c=(B@np.column_stack((np.ones(len(ix)),yy,yy*(p>=.5),h))).T
    lifts=np.column_stack((l,f,c))/np.maximum(n,1)[:,None]-h.mean(axis=0)
    return dict(n=n,events=events,harm=lifts.sum(axis=1),lifts=lifts,recall_gap=tp/np.maximum(events,1)-tp_total(yy,p))
def tp_total(yy,p):return (yy*(p>=.5)).sum()/yy.sum()
def fit(ix,j,seed,w=None):
    m=e.H.model_factory(model,seed)
    m.fit(X.iloc[ix],y[ix],**({} if w is None else {'model__sample_weight':w}))
    return np.clip(m.predict_proba(X.iloc[j])[:,1],1e-6,1-1e-6)
def oof(ix,seed):
    pr=np.zeros(len(ix))
    _,idx=np.unique(g[ix],return_inverse=True)
    fold=np.random.default_rng(seed).permutation(idx.max()+1)[idx]%3
    for k in range(3):pr[fold==k]=fit(ix[fold!=k],ix[fold==k],seed+k)
    return pr
def wts(ix,sel,h,lam):
    hn=np.maximum(h[sel],0)
    return np.clip(1+lam*y[ix]*(M[np.ix_(ix,sel)]@np.maximum(.1,hn/max(hn.max(),1e-12))),1,5)
def run(rep):
    seed=173100+rep
    rng=np.random.default_rng(seed)
    mult=np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))[inv]
    tr=np.repeat(np.arange(len(y)),mult)
    te=np.flatnonzero(mult==0)
    ai,bi=next(GroupShuffleSplit(1,test_size=.2,random_state=seed).split(tr,groups=g[tr]))
    a,b=tr[ai],tr[bi]
    pa=oof(a,seed)
    pb=fit(a,b,seed)
    sa=stats(a,pa)
    sb=stats(b,pb)
    la,lb=sa['lifts'],sb['lifts']
    persist=((la>0)&(lb>[.02,.02,.01])).any(axis=1)|((sa['recall_gap']<0)&(sb['recall_gap']<-.03))
    enrich=(la>[.02,.02,.01]).any(axis=1)|(sa['recall_gap']<-.03)
    def good(s,n,t):return (s['n']>=np.ceil(t*n))&(s['events']>=10)&(s['n']-s['events']>=1)&(s['harm']>0)
    ok=good(sa,len(a),.005)&good(sb,len(b),.003)&persist&(clinical|enrich)
    ind=np.flatnonzero(ok)
    score=.6*sa['harm']/sa['harm'][ok].max()+.3*(clinical&enrich)+.1*sa['n']/sa['n'][ok].max()
    order=ind[np.argsort(-score[ind],kind='stable')]
    top=e.diverse(order,M[a],5)
    t=e.threshold(y[a],pa)
    aps=lambda pr:average_precision_score(y[b],pr)
    brier=lambda pr:np.mean((y[b]-pr)**2)
    ap0,bs0=aps(pb),brier(pb)
    hits=M[np.ix_(b,top)]&(y[b,None]==1)
    options=[]
    for lam,k in e.CONFIGS[1:]:
        pr=fit(a,b,seed,wts(a,top[:k],sa['harm'],lam))
        ap,bs=aps(pr),brier(pr)
        if ap>=ap0-.005 and bs<=bs0+.01:
            sens=(((pr>=t)[:,None]&hits).sum(axis=0)/hits.sum(axis=0)).mean()
            options.append(((sens,ap,-bs),lam,k))
    _,lam,k=max(options,key=lambda x:x[0]) if options else (None,0,0)
    sel=top[:k]
    sf=stats(tr,oof(tr,seed))
    p0=fit(tr,te,seed)
    p1=fit(tr,te,seed,wts(tr,sel,sf['harm'],lam)) if k else p0
    so=stats(te,p0)
    result=dict(rep=rep,seed=seed,n_oob=len(te),qualified=len(ind),top=[names[j] for j in top],k=k,lam=lam,
       selected=[names[j] for j in sel],oob_harm=[float(so['harm'][j]) for j in top],
       delta_ap=average_precision_score(y[te],p1)-average_precision_score(y[te],p0),delta_brier=np.mean((p1-y[te])**2-(p0-y[te])**2))
    (OUT/f'rep_{rep:03}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(rep,k,lam,round(time.time()-start,1),flush=True)
with threadpool_limits(limits=1):
    start=time.time()
    for rep in range(int(sys.argv[1]),51,int(sys.argv[2])):
        if not (OUT/f'rep_{rep:03}.json').exists():run(rep)
