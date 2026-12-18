"""Training-only one-at-a-time sensitivity analysis of candidate cutoffs.

Recomputes inner discovery/selection predictions for the locked public Kaggle
protocol, varies only prespecified support/error thresholds, and never inspects
outer-test outcomes. This is a selection-stability analysis, not a performance
comparison or clinical validation.
"""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

import independent_discovery as exp

OUT = ROOT / 'R1' / 'Experiments' / 'Threshold_Sensitivity'
OUT.mkdir(parents=True, exist_ok=True)
SEED = exp.SEED
SUPPORT = {'discovery': .005, 'selection': .003}
ERR = {'logloss': .02, 'fn': .02, 'hcc': .01, 'recall_gap': .03}

SCENARIOS = {
    'primary': {},
    'support_half': {'support_scale': .5},
    'support_double': {'support_scale': 2.0},
    'logloss_half': {'logloss_scale': .5},
    'logloss_double': {'logloss_scale': 2.0},
    'fn_half': {'fn_scale': .5},
    'fn_double': {'fn_scale': 2.0},
    'hcc_half': {'hcc_scale': .5},
    'hcc_double': {'hcc_scale': 2.0},
    'recall_gap_less_strict': {'recall_scale': 2/3},
    'recall_gap_more_strict': {'recall_scale': 5/3},
    'all_error_half': {'error_scale': .5},
    'all_error_double': {'error_scale': 2.0},
}

def select(y, pa, a, pb, b, masks, clinical, spec):
    support_scale = spec.get('support_scale', 1.0)
    common_error = spec.get('error_scale', 1.0)
    t_ll = ERR['logloss'] * spec.get('logloss_scale', common_error)
    t_fn = ERR['fn'] * spec.get('fn_scale', common_error)
    t_hcc = ERR['hcc'] * spec.get('hcc_scale', common_error)
    t_rec = ERR['recall_gap'] * spec.get('recall_scale', common_error)
    sa = exp.stat(y[a], pa, masks[a]); sb = exp.stat(y[b], pb, masks[b])
    la, lb = sa['lifts'], sb['lifts']
    ga = sa['recall_gap']; gb = sb['recall_gap']
    enriched_a = (la[:, 0] > t_ll) | (la[:, 1] > t_fn) | (la[:, 2] > t_hcc) | (ga < -t_rec)
    persisted = (((la[:, 0] > 0) & (lb[:, 0] > t_ll)) |
                 ((la[:, 1] > 0) & (lb[:, 1] > t_fn)) |
                 ((la[:, 2] > 0) & (lb[:, 2] > t_hcc)) |
                 ((ga < 0) & (gb < -t_rec)))
    n_a, e_a = sa['n'], sa['events']
    n_b, e_b = sb['n'], sb['events']
    ok = ((n_a >= np.ceil(SUPPORT['discovery'] * support_scale * len(a))) &
          (e_a >= 10) & ((n_a - e_a) >= 1) & (sa['harm'] > 0) &
          (clinical | enriched_a) &
          (n_b >= np.ceil(SUPPORT['selection'] * support_scale * len(b))) &
          (e_b >= 10) & ((n_b - e_b) >= 1) & (sb['harm'] > 0) & persisted)
    order = np.flatnonzero(ok)
    if not order.size:
        return [], int(ok.sum())
    hn = np.maximum(sa['harm'], 0)
    hn = hn / max(float(hn[order].max()), 1e-12)
    sn = n_a / max(float(n_a[order].max()), 1.0)
    dual = clinical & enriched_a
    score = .60 * hn + .30 * dual + .10 * sn
    order = order[np.argsort(-score[order], kind='stable')]
    return exp.diverse(order, masks[a], 5), int(ok.sum())

def run():
    d, X, y, g = exp.read_data()
    ids, masks, clinical, descriptors = exp.library(d)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    records=[]
    for model in exp.MODELS:
        for fold, (tr, outer_test) in enumerate(split.split(X, y, g), start=1):
            fit_i, sel_i = next(GroupShuffleSplit(1, test_size=.2, random_state=SEED+fold).split(X.iloc[tr], y[tr], g[tr]))
            a, b = tr[fit_i], tr[sel_i]
            pa = exp.oof(model, X.iloc[a].reset_index(drop=True), y[a], g[a], SEED+fold)
            pb = exp.fit(model, X.iloc[a], y[a], X.iloc[b], SEED+fold)
            chosen={}
            for scenario, spec in SCENARIOS.items():
                picked, qn=select(y,pa,a,pb,b,masks,clinical,spec)
                chosen[scenario]=picked
                records.append({'model':model,'fold':fold,'scenario':scenario,
                    'qualified_candidates':qn,'top5_rules':' ; '.join(' AND '.join(ids[j]) for j in picked),
                    'selected_count':len(picked),'outer_test_n':len(outer_test)})
            base=set(chosen['primary'])
            for row in records[-len(SCENARIOS):]:
                current=set(chosen[row['scenario']])
                row['top5_jaccard_vs_primary']=len(base&current)/max(len(base|current),1)
                row['identical_top5_vs_primary']=int(base==current)
            print(f'DONE {model} fold {fold}', flush=True)
    df=pd.DataFrame(records)
    df.to_csv(OUT/'threshold_sensitivity_by_model_fold.csv',index=False,float_format='%.6f')
    summary=(df.groupby(['scenario'],as_index=False)
        .agg(mean_qualified_candidates=('qualified_candidates','mean'),
             mean_top5_jaccard=('top5_jaccard_vs_primary','mean'),
             min_top5_jaccard=('top5_jaccard_vs_primary','min'),
             identical_top5_fits=('identical_top5_vs_primary','sum')))
    summary.to_csv(OUT/'threshold_sensitivity_summary.csv',index=False,float_format='%.6f')
    manifest={'source':'Public Kaggle triage dataset','seed':SEED,'models':exp.MODELS,
        'outer_folds':5,'fit_selection_split':'same profile-grouped 80/20 selection split as primary nested analysis',
        'scenario_definitions':SCENARIOS,'primary_support':SUPPORT,'primary_error_thresholds':ERR,
        'inference_boundary':'All thresholds are varied using inner fit/selection data only. No outer-test labels or metrics are used. Results describe candidate eligibility and top-five membership stability, not predictive benefit or clinical utility.',
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/'threshold_sensitivity_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(summary.to_string(index=False))

if __name__ == '__main__': run()
