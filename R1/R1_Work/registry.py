from pathlib import Path
import sys,os,json,shutil
W=Path(__file__).resolve().parent
I=W.parent
ROOT=I.parent
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='2'
B=ROOT/'basic_slice_prem'
N=B/'Notebooks'
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as ap,roc_auc_score
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
O=W/'Registry';O.mkdir(exist_ok=True)
df=pd.read_csv(N/'df_with_diagnostics.csv',low_memory=False)
sm=pd.read_csv(N/'slice_membership.csv').drop(columns='fever_temp').astype(bool)
y=df.y.to_numpy(int)
key='unclassified_and_vitals_missing_ge_3';alias='err_unclassified_and_missingness'
principal='abdominal_pain_and_hr_missing'
dual={principal,'ckd_and_spo2_missing'}
ge2=df.unclassified.eq(1)&df.vitals_missing_count.ge(2)
assert ge2.sum()==20962 and sm[key].sum()==13868 and (sm[key]&~ge2).sum()==0
assert sm[principal].equals(df.hr_missing.eq(1)&df.abdominal_pain.eq(1))
assert sm['ckd_and_spo2_missing'].equals(df.ckd.eq(1)&df.spo2_missing.eq(1))
for k,mask in [('fever_temp_flag',df.temperature.ge(100.4)),('hypothermia_flag',df.temperature.lt(95))]:
 assert (df.loc[df.temperature.notna(),k].eq(1)==mask[df.temperature.notna()]).all()
 df[k]=mask.astype(float).where(df.temperature.notna())
diag=df[['oof_logloss','false_negative_05','high_conf_contradiction']].astype(float).sum(axis=1)
hh={k:float(diag[v].mean()-diag.mean()) for k,v in sm.items()}
assert max(abs(pd.read_csv(N/'slice_harm.csv',index_col=0).iloc[:,0].loc[k]-v)for k,v in hh.items())<1e-7
hh[alias]=float(diag[ge2].mean()-diag.mean())
pool=pd.read_csv(N/'nb8_asap_candidate_pool_with_ablations.csv')
pool=pool[pool.slice_name!='fever_temp'].copy()
pool.loc[pool.slice_name==alias,'membership_name']=alias
pool['H']=pool.membership_name.map(hh)
pool['dual']=pool.membership_name.isin(dual).astype(int)
checks=['asap_support_pass','asap_persistence_pass','asap_plausibility_pass','asap_artifact_pass','asap_redundancy_pass']
ab=[]
for col in ['none',*checks[2:3],checks[1],*checks[3:]]:
 good=pool[pool.H.gt(0)&pool[[x for x in checks if x!=col]].eq(1).all(axis=1)]
 if col=='none':eligible=good.copy()
 ab.append(dict(disabled=col,labels=len(good),distinct=good.membership_name.nunique(),added='|'.join(sorted(set(good.slice_name)-set(eligible.slice_name)))))
pd.DataFrame(ab).to_csv(O/'ablation.csv',index=False)
pool[['slice_name','membership_name','H','dual',*checks]].to_csv(O/'candidate_audit.csv',index=False)
v=eligible.set_index('slice_name');assert len(v)==11
v['h']=v.H/v.H.max();v['s']=v.train_n/v.train_n.max()
def rank(a,b,c):
 score=a*v.h+b*v.dual+c*v.s
 return score.sort_values(ascending=False,kind='stable').index.tolist()
ref=rank(.6,.3,.1);alt=rank(.6/.7,0,.1/.7)
v['score']=.6*v.h+.3*v.dual+.1*v.s
v.loc[ref,['train_n','H','h','dual','s','score']].to_csv(O/'ranking.csv')
rows=[]
for t in pd.read_csv(N/'nb8_asap_constrained_weight_grid_summary.csv').itertuples():
 r=rank(t.w_harm,t.w_provenance,t.w_support)
 rows.append(dict(scheme=t.scheme,top10='|'.join(r[:10]),rho=spearmanr(range(len(r)),[r.index(k)for k in ref]).statistic,**{f'j{n}':len(set(r[:n])&set(ref[:n]))/len(set(r[:n])|set(ref[:n])) for n in (5,7,10)}))
pd.DataFrame(rows).to_csv(O/'grid.csv',index=False)
print('ablation',ab,'ge2 H',hh[alias],ref,alt)
weights={'ERM':np.ones(len(y))}
for i,ranking in enumerate([ref,alt,ref,alt],1):
 w=np.ones(len(y))
 for k in ranking[:10]:
  w[sm[k].values]+=1.5*v.loc[k,'h']*(1.5 if i in [2,3] and k in dual else 1)
 weights['P'+str(i)]=np.minimum(w,5)
pos=pd.Series({k:h for k,h in hh.items() if h>0 and k!=alias}).sort_values(ascending=False)
h=(pos-pos.min())/(pos.max()-pos.min());w=np.ones(len(y))
for i,k in enumerate(h.index):w[sm[k].values]+=(1.2*h[k] if i<5 else 0)+1.5*h[k]**2+2*(k==principal)
weights['Combined']=w/w.mean()
cat=['arrival_mode','arrival_month','arrival_day','arrival_hour_bin']
drop={'y','disposition','arrival_hour_bin_raw','oof_pred_proba','oof_logloss','oof_pred_label_05','oof_error_05','false_negative_05','high_conf_contradiction','suspicious_targeted_flag'}
num=[c for c in df.columns if c not in drop and c not in cat and not c.startswith(('p_','w_')) and pd.api.types.is_numeric_dtype(df[c])]
assert len(num)==53
(O/'inputs.json').write_text(json.dumps(dict(numeric=num,categorical=cat)))
X=df[num+cat]
def fit(w):
 pr=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cat)])
 pipe=Pipeline([('pr',pr),('lr',LogisticRegression(max_iter=5000,solver='lbfgs'))])
 p=np.empty(len(y))
 for tr,te in StratifiedKFold(5,shuffle=True,random_state=42).split(X,y):
  pipe.fit(X.iloc[tr],y[tr],**({} if w is None else {'lr__sample_weight':w[tr]}))
  p[te]=pipe.predict_proba(X.iloc[te])[:,1]
 return np.clip(p,1e-6,1-1e-6)
def metric(y,p,t=.5):
 z=p>=t;return dict(AUROC=roc_auc_score(y,p),AP=ap(y,p),Brier=np.mean((y-p)**2),Recall=y[z].sum()/y.sum(),Precision=y[z].mean())
globalrows=[];sr=[];boot={};pred={}
m=sm[principal].values;yy=y[m]
ix=np.random.default_rng(42).integers(0,len(yy),(1000,len(yy)))
with threadpool_limits(2):
 for name,w in weights.items():
  same=next((k for k in pred if np.array_equal(w,weights[k])),None)
  p=pred[same] if same else fit(None if name=='ERM' else w)
  pred[name]=p
  ss=[]
  for k in ref:
   mask=sm[k].values;mm=metric(y[mask],p[mask]);ss.append(mm['AP'])
   sr.append(dict(arm=name,rule=k,n=mask.sum(),**mm))
  ps=p[m];globalrows.append(dict(arm=name,**metric(y,p),mean_AP=np.mean(ss),min_AP=min(ss),principal_AP=ap(yy,ps),principal_Brier=np.mean((yy-ps)**2),recall50=metric(yy,ps)['Recall'],recall48=metric(yy,ps,.48)['Recall'],precision48=metric(yy,ps,.48)['Precision']))
  print(name,globalrows[-1],flush=True)
  if name in ['ERM','P3']:
   boot[name]=np.array([[ap(yy[a],ps[a]),np.mean((yy[a]-ps[a])**2)] for a in ix])
pd.DataFrame(globalrows).to_csv(O/'performance.csv',index=False)
pd.DataFrame(sr).to_csv(O/'by_rule.csv',index=False)
boot['difference']=boot['P3']-boot['ERM']
pd.DataFrame([dict(arm=k,metric=f,mean=z[:,j].mean(),low=np.quantile(z[:,j],.025),high=np.quantile(z[:,j],.975)) for k,z in boot.items()for j,f in enumerate(['AP','Brier'])]).to_csv(O/'intervals.csv',index=False)
