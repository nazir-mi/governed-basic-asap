from pathlib import Path
import sys,os,json,shutil
W=Path(__file__).resolve().parent
I=W.parent
ROOT=I.parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='2'
B=ROOT/'basic_slice_prem'
N=B/'Notebooks'
import numpy as np,pandas as pd
sys.path.insert(0,str(I/'Code'))
import independent_discovery as e
from sklearn.model_selection import StratifiedGroupKFold,GroupShuffleSplit
from threadpoolctl import threadpool_limits
O=W/'Prevalence';O.mkdir(exist_ok=True)
d,X,y,g=e.read_data();ids,M,clin,_=e.library(d)
def summary(a,p):
    ma=M[a];ya=y[a];sig=e.diagnostics(ya,p); pos=ya==1
    # Separate sufficient statistics, no row data written
    parts=[]
    for keep in [pos,~pos]:
        z=ma[keep]
        parts.append((z.sum(0),z.T@sig[keep],sig[keep].sum(0),keep.sum()))
    return parts
def stats(zz,t):
    (ne,pe,qe,ke),(nn,pn,qn,kn)=zz
    n=ne+nn;w=1 if t==0 else (t/(1-t))*kn/ke
    means=(pe*w+pn)/np.maximum((ne*w+nn)[:,None],1e-12)
    L=means-(qe*w+qn)/(ke*w+kn)
    gap=qe[1]/ke-pe[:,1]/np.maximum(ne,1)
    return n,ne,L,L.sum(1),gap
def choose(a,za,zb,t):
    n,ne,l,h,r=stats(za,t);nb,eb,b,hb,rb=stats(zb,t)
    limits=np.array([.02,.02,.01])
    ok=(n>=np.ceil(.005*n_a))&(ne>=10)&(ne<n)&(h>0)&(clin|(l>limits).any(1)|(r<-.03))
    ok&=(nb>=np.ceil(.003*n_b))&(eb>=10)&(eb<nb)&(hb>0)&(((l>0)&(b>limits)).any(1)|((r<0)&(rb<-.03)))
    dual=clin&((l>limits).any(1)|(r<-.03))
    if not ok.any():return [],0
    z=.6*h/h[ok].max()+.3*dual+.1*n/n[ok].max()
    ind=np.flatnonzero(ok);order=ind[np.argsort(-z[ind],kind='stable')]
    return [' AND '.join(ids[k])for k in e.diverse(order,M[a],5)],int(ok.sum())
with threadpool_limits(2):
 for model in e.MODELS:
    for fold,(tr,te) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=e.SEED).split(X,y,g),1):
        tag=model.replace(' ','_')+'_fold'+str(fold);path=O/(tag+'.json')
        if path.exists():continue
        fi,vi=next(GroupShuffleSplit(1,test_size=.2,random_state=e.SEED+fold).split(X.iloc[tr],y[tr],g[tr]))
        a,b=tr[fi],tr[vi];n_a=len(a);n_b=len(b)
        assert not np.intersect1d(g[a],g[b]).size and not np.intersect1d(g[tr],g[te]).size
        pa=e.oof(model,X.iloc[a].reset_index(drop=True),y[a],g[a],e.SEED+fold)
        pb=e.fit(model,X.iloc[a],y[a],X.iloc[b],e.SEED+fold)
        za=summary(a,pa);zb=summary(b,pb)
        base,num=choose(a,za,zb,0)
        old=json.loads((e.OUT/'checkpoints'/(tag+'.json')).read_text())
        assert base==old['score_sensitivity'][0]['top5'],(base,old['score_sensitivity'][0])
        result=[]
        for t in [0,155/1589,1945/12598,.2,.4]:
            rules,count=choose(a,za,zb,t)
            result.append(dict(model=model,fold=fold,target=t,qualified=count,jaccard=len(set(base)&set(rules))/len(set(base)|set(rules)),principal=int('abdominal_pain AND hr_missing'in rules),rules=' | '.join(rules)))
        path.write_text(json.dumps(result));print(tag,flush=True)
v=pd.DataFrame([r for f in sorted(O.glob('*fold*.json'))for r in json.loads(f.read_text())])
assert len(v)==100
v.to_csv(O/'prevalence_by_fold.csv',index=False)
print(v.groupby('target').agg({'jaccard':['mean','min'],'principal':'sum','qualified':'mean'}))
