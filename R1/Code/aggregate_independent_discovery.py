"""Aggregate frozen fold outputs; never refits or alters the locked run."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

import independent_discovery as exp
OUT=ROOT/'R1/Experiments/Independent_Discovery_v2'
AGG=OUT/'aggregate'; AGG.mkdir(parents=True,exist_ok=True)
MODELS=exp.MODELS
ARMS=['ERM','BASiC_ASAP','ERM_matched_sensitivity','ERM_matched_specificity','ERM_recalibrated']

def metrics(y,p,t,w=None):
    return {'AUPRC':float(average_precision_score(y,p,sample_weight=w)),
            'Brier':float(brier_score_loss(y,p,sample_weight=w)),
            'Sensitivity':float(np.average((p>=t)&(y==1),weights=w)/np.average(y==1,weights=w)),
            'Specificity':float(np.average((p<t)&(y==0),weights=w)/np.average(y==0,weights=w))}

def load():
    all_rows={m:[] for m in MODELS}; checkpoints={m:[] for m in MODELS}
    for m in MODELS:
        for fold in range(1,6):
            tag=m.replace(' ','_')+f'_fold{fold}'
            cp=OUT/'checkpoints'/f'{tag}.json'; npz=OUT/'local_predictions'/f'{tag}.npz'
            if not cp.exists() or not npz.exists(): raise FileNotFoundError(f'Missing completed fold: {tag}')
            j=json.loads(cp.read_text(encoding='utf-8')); z=np.load(npz)
            row={'model':m,'fold':fold,'source_row':z['source_row'],'group':z['group'],'y':z['y'],
                 'erm':z['erm'],'repair':z['repair'],'recalibrated':z['recalibrated'],
                 'checkpoint':j}
            all_rows[m].append(row); checkpoints[m].append(j)
    return all_rows,checkpoints

def bootstrap(rows, seed=20261211, B=1000):
    # Paired resampling of exact predictor-profile clusters, conditional on frozen out-of-fold predictions.
    y=np.concatenate([r['y'] for r in rows]); g=np.concatenate([r['group'] for r in rows])
    pred={a:np.concatenate([r['erm'] if a.startswith('ERM') and a!='ERM_recalibrated' else r['recalibrated'] if a=='ERM_recalibrated' else r['repair'] for r in rows]) for a in ARMS}
    th={a:np.concatenate([np.full(len(r['y']),next(x['threshold'] for x in r['checkpoint']['metrics'] if x['arm']==a)) for r in rows]) for a in ARMS}
    # Generate cluster multiplicities efficiently from a stable integer map.
    _, inv=np.unique(g,return_inverse=True); ng=int(inv.max())+1
    rng=np.random.default_rng(seed); diffs={'BASiC_ASAP':{k:[] for k in ('AUPRC','Brier','Sensitivity')}}
    for _ in range(B):
        cnt=np.bincount(rng.integers(0,ng,size=ng),minlength=ng)
        w=cnt[inv].astype(float)
        if w.sum()==0: continue
        base=metrics(y,pred['ERM'],th['ERM'],w)
        a='BASiC_ASAP'; m=metrics(y,pred[a],th[a],w)
        for k in diffs[a]: diffs[a][k].append(m[k]-base[k])
    return {a:{k:[float(np.quantile(v,.025)),float(np.quantile(v,.975))] for k,v in obj.items()} for a,obj in diffs.items()}

def main():
    all_rows,cps=load(); summary=[]; fold_rows=[]; stability=[]; local=[]
    for m in MODELS:
        rows=sorted(all_rows[m],key=lambda r:r['fold'])
        for r in rows:
            cp=r['checkpoint']; met={x['arm']:x for x in cp['metrics']}
            for a in ARMS:
                fold_rows.append({'model':m,'fold':r['fold'],**met[a]})
            for rule in cp['selected_rules']:
                match=next(x for x in cp['discovered_rules'] if x['rule']==rule)
                stability.append({'model':m,'fold':r['fold'],'rule':rule,'outer_n':match['outer_n'],'outer_events':match['outer_events'],
                                  'outer_harm':match['outer_harm'],'selected_for_repair':True})
        pooled={}
        for a in ARMS:
            y=np.concatenate([r['y'] for r in rows])
            if a=='ERM': p=np.concatenate([r['erm'] for r in rows])
            elif a=='ERM_recalibrated': p=np.concatenate([r['recalibrated'] for r in rows])
            elif a=='BASiC_ASAP': p=np.concatenate([r['repair'] for r in rows])
            else: p=np.concatenate([r['erm'] for r in rows])
            t=np.concatenate([np.full(len(r['y']),next(x['threshold'] for x in r['checkpoint']['metrics'] if x['arm']==a)) for r in rows])
            pooled[a]=metrics(y,p,t)
            summary.append({'model':m,'arm':a,'n':len(y),'events':int(y.sum()),'prevalence':float(y.mean()),**pooled[a]})
        wsum=[r['checkpoint']['weight_summary'] for r in rows]
        chosen=[r['checkpoint']['selected_rules'] for r in rows]
        for rule in sorted(set.union(*(set(x) for x in chosen))):
            stability.append({'model':m,'fold':'selection_frequency','rule':rule,'outer_n':None,'outer_events':None,'outer_harm':None,'selected_for_repair':sum(rule in x for x in chosen)/len(chosen)})
        for r in rows:
            j=r['checkpoint']; chosenrules=j['selected_rules']
            mm={x['arm']:x for x in j['metrics']}
            local.append({'model':m,'fold':r['fold'],'selected_rules':' ; '.join(chosenrules),'selected_count':len(chosenrules),
                          'selected_lambda':j['metrics'][1]['lambda'] if len(j['metrics'])>1 else None,
                          'weight_min':j['weight_summary']['min'],'weight_max':j['weight_summary']['max'],
                          'weight_mean':j['weight_summary']['mean'],'weighted_n':j['weight_summary']['weighted_n'],
                          'ERM_AUPRC':mm['ERM']['AUPRC'],'repair_AUPRC':mm['BASiC_ASAP']['AUPRC'],
                          'ERM_Brier':mm['ERM']['Brier'],'repair_Brier':mm['BASiC_ASAP']['Brier'],
                          'ERM_Sensitivity':mm['ERM']['Sensitivity'],'repair_Sensitivity':mm['BASiC_ASAP']['Sensitivity'],
                          'matched_sensitivity_threshold':mm['ERM_matched_sensitivity']['threshold'],
                          'matched_specificity_threshold':mm['ERM_matched_specificity']['threshold']})
    pd.DataFrame(summary).to_csv(AGG/'pooled_oof_metrics.csv',index=False,float_format='%.8f')
    pd.DataFrame(fold_rows).to_csv(AGG/'fold_metrics.csv',index=False,float_format='%.8f')
    pd.DataFrame(stability).to_csv(AGG/'discovery_selection_stability.csv',index=False,float_format='%.8f')
    pd.DataFrame(local).to_csv(AGG/'fold_repair_details.csv',index=False,float_format='%.8f')
    intervals={m:bootstrap(all_rows[m],seed=20261211+i,B=1000) for i,m in enumerate(MODELS)}
    (AGG/'paired_profile_bootstrap_intervals.json').write_text(json.dumps(intervals,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
    print('\nBootstrap intervals:',json.dumps(intervals,indent=2))
if __name__=='__main__': main()
