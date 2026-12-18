"""Compare fitted leaf partitions and probabilities before and after temperature conversion."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

N=Path(__file__).resolve().parents[2]/'basic_slice_prem/Notebooks'
cols=['abdominal_pain', 'chest_pain', 'back_pain', 'headache', 'cough', 'dizziness', 'arm_pain', 'breast_pain', 'dental_pain', 'diarrhea', 'ear_pain', 'eye_pain', 'fever', 'pelvic_pain', 'unclassified', 'ckd', 'dm', 'htn', 'chd', 'asthma', 'bronchitis', 'glaucoma', 'hepatitis', 'paralysis', 'pneumonia', 'sicklecell', 'arrival_mode_missing', 'hr_missing', 'pulse_rate_missing', 'bp_systolic_missing', 'bp_diastole_missing', 'respiratory_missing', 'temperature_missing', 'spo2_missing', 'vitals_missing_count', 'heart_rate_disagreement_flag', 'tachycardia_flag', 'hypotension_flag', 'tachypnea_flag', 'hypoxia_flag', 'fever_temp_flag', 'hypothermia_flag']
d=pd.read_csv(N/'triage_train_diagnostics.csv',low_memory=False)
assert len(d)==142972
d['tachycardia_flag']=d.heart_rate_final.gt(100)
d['tachypnea_flag']=d.respiratory.gt(20)
d['hypoxia_flag']=d.spo2.lt(95)
d['hypotension_flag']=d.bp_systolic.lt(90)
results={};baseline={};print(len(cols))
for run in ['legacy','celsius']:
 t=d.temperature if run=='legacy' else (d.temperature-32)*5/9
 d['fever_temp_flag']=t.ge(38)
 d['hypothermia_flag']=t.lt(36)
 X=d[cols].fillna(0).astype(float)
 print(run,int(X.fever_temp_flag.sum()),int(X.hypothermia_flag.sum()))
 results[run]={}
 for target in ['high_loss_top10','false_negative_05','high_conf_contradiction']:
  m=DecisionTreeClassifier(max_depth=3,min_samples_leaf=1000,random_state=42).fit(X,d[target].astype(int))
  txt=export_text(m,feature_names=cols).strip()
  results[run][target]=txt
  print(target,txt==results['legacy'][target],m.get_n_leaves(),[q for q in txt.splitlines() if 'temp' in q])
  if run=='legacy':baseline[target]=(m.apply(X),m.predict_proba(X)[:,1])
  else:
   old,z=baseline[target]; leaves=m.apply(X)
   print('partition bijection, probability changes',target,len(set(zip(old,leaves))),len(set(old)),len(set(leaves)),int((z!=m.predict_proba(X)[:,1]).sum()))
   assert len(set(zip(old,leaves)))==len(set(old))==len(set(leaves))
   assert np.array_equal(z,m.predict_proba(X)[:,1])
