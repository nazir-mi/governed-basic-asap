"""Grouped, fold-aligned evaluation of the fixed registry.

Patient/encounter-level audit files stay local.
The fixed registry is a previously developed audit set, not a new
independent discovery cohort. No demographic-fairness inference is made.
"""
from __future__ import annotations
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '4'
import argparse, ast, hashlib, json, platform, shutil, sys, time, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
import numpy as np
import pandas as pd
import sklearn, xgboost, lightgbm
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent/'Robust'
DATA = ROOT / 'basic_slice_prem/Data/Raw/triage_cleaned_working.csv'
MEM = ROOT / 'basic_slice_prem/Notebooks/slice_membership.csv'
SOURCE=OUT.parent/'fixed_helpers.py'
OUT.mkdir(exist_ok=True)
(OUT / 'local_audit').mkdir(exist_ok=True)
(OUT / 'checkpoints').mkdir(exist_ok=True)
SEED = 20260828
CONFIGS = [(0., 0), (.5, 3), (1., 3), (2., 3), (.5, 5), (1., 5), (2., 5)]

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()

def load_helpers():
    # Load the fixed-registry model and metric definitions.

    tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'))
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'mkdir')]
    tree.body = [n for n in tree.body if not (isinstance(n, ast.Import)
        and any(a.name.startswith('matplotlib') for a in n.names))]
    module = types.ModuleType('historical_attribute_free_helpers')
    module.__file__ = str(SOURCE)
    exec(compile(tree, str(SOURCE), 'exec'), module.__dict__)
    return module

H = load_helpers()
MODELS = H.MODELS
ARMS = ['ERM', 'BASiC_ASAP', *H.BASELINE_ARMS]

def load_data():
    needed=['age','bp_diastole','bp_systolic','heart_rate_final','respiratory','spo2','temperature',
        'abdominal_pain','chest_pain','back_pain','headache','dm','ckd','arm_pain','breast_pain',
        'dental_pain','ear_pain','eye_pain','pelvic_pain','unclassified','htn','chd','y']
    raw = pd.read_csv(DATA, usecols=needed, low_memory=False)
    X = H.transport(raw)
    y = raw.y.to_numpy(int)
    groups = H.profile_groups(X)
    sm = pd.read_csv(MEM).drop(columns='fever_temp').astype('int8')
    assert len(raw) == len(sm) == 204247
    assert set(np.unique(y)) == {0, 1}
    assert not X.columns.isin(['gender', 'sex', 'race', 'ethnicity']).any()
    return X, y, groups, sm

def fit(name, X, y, target, seed, weights=None):
    model = H.model_factory(name, seed)
    if 'n_jobs' in model.named_steps['model'].get_params(): model.set_params(model__n_jobs=3)
    with threadpool_limits(limits=3):
        model.fit(X, y, **({} if weights is None else {'model__sample_weight': weights}))
        return np.clip(model.predict_proba(target)[:, 1], 1e-6, 1-1e-6)

def oof(name, X, y, groups, seed):
    pred = np.full(len(y), np.nan)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(splitter.split(X, y, groups), 1):
        assert not np.intersect1d(groups[tr], groups[te]).size
        assert np.isnan(pred[te]).all()
        pred[te] = fit(name, X.iloc[tr], y[tr], X.iloc[te], seed+k)
    assert np.isfinite(pred).all()
    return pred

def select(name, X, y, groups, sm, seed, slug):
    fi, vi = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(X, y, groups))
    assert not np.intersect1d(groups[fi], groups[vi]).size
    diag = oof(name, X.iloc[fi].reset_index(drop=True), y[fi], groups[fi], seed)
    ranking = H.basic_ranking(y[fi], diag, sm.iloc[fi].reset_index(drop=True))
    threshold = H.choose_threshold(y[fi], diag)
    base = fit(name, X.iloc[fi], y[fi], X.iloc[vi], seed)
    bm = H.global_metrics(y[vi], base, threshold)
    rows = []
    for lam, topk in CONFIGS:
        w, names = H.basic_weights(y[fi], sm.iloc[fi].reset_index(drop=True), ranking, lam, topk)
        pred = base if lam == 0 else fit(name, X.iloc[fi], y[fi], X.iloc[vi], seed, w)
        met = H.global_metrics(y[vi], pred, threshold)
        tab = H.slice_metrics(y[vi], pred, threshold, sm.iloc[vi].reset_index(drop=True), names)
        utility = float(tab.Sensitivity.mean()) if not tab.empty else np.nan
        rows.append({'lambda': lam, 'top_k': topk, 'selected_slices': '|'.join(names),
            'target_sensitivity': utility, 'AUPRC': met['AUPRC'], 'Brier': met['Brier'],
            'eligible': met['AUPRC'] >= bm['AUPRC']-.005 and met['Brier'] <= bm['Brier']+.010})
    grid = pd.DataFrame(rows)
    eligible = grid[grid.eligible & grid.target_sensitivity.notna() & grid['lambda'].gt(0)]
    choice = grid.iloc[0] if eligible.empty else eligible.sort_values(
        ['target_sensitivity', 'AUPRC', 'Brier'], ascending=[False, False, True], kind='stable').iloc[0]
    grid.to_csv(OUT / f'checkpoints/{slug}_selection_grid.csv', index=False)
    return float(choice['lambda']), int(choice.top_k), fi, vi

def run(models):
    X, y, groups, sm = load_data()
    ref=np.zeros(len(y),dtype=int)
    for j,(_,tt) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(X,y,groups),1):ref[tt]=j
    assign=pd.DataFrame(dict(source_row=np.arange(len(y)),profile_group=groups,outer_fold=ref,y=y))
    assert assign.groupby('profile_group').outer_fold.nunique().max()==1
    assign.to_csv(OUT/'local_audit/outer_fold_assignment.csv',index=False)
    assert np.array_equal(assign.y, y) and np.array_equal(assign.profile_group.to_numpy('uint64'), groups)
    fixed = assign.outer_fold.to_numpy(int)
    for mi, name in enumerate(MODELS):
        if name not in models: continue
        for fold in range(1, 6):
            slug = name.replace(' ', '_') + f'_fold{fold}'
            done = OUT / f'checkpoints/{slug}_complete.json'
            if done.exists(): print('SKIP verified checkpoint', slug, flush=True); continue
            started = time.time()
            tr, te = np.flatnonzero(fixed != fold), np.flatnonzero(fixed == fold)
            xx, yy, gg, mm = X.iloc[tr].reset_index(drop=True), y[tr], groups[tr], sm.iloc[tr].reset_index(drop=True)
            print('START', slug, 'train', len(tr), 'test', len(te), flush=True)
            lam, topk, fi, vi = select(name, xx, yy, gg, mm, SEED+mi*100+fold, slug)
            roles = pd.DataFrame({'source_row': tr, 'inner_selection_role': 'fit'})
            roles.loc[vi, 'inner_selection_role'] = 'validation'
            roles.to_csv(OUT / f'local_audit/{slug}_selection_roles.csv', index=False)
            diag = oof(name, xx, yy, gg, SEED+fold)
            ranking = H.basic_ranking(yy, diag, mm)
            threshold = H.choose_threshold(yy, diag)
            bw, selected = H.basic_weights(yy, mm, ranking, lam, topk)
            if lam == 0: selected = []
            ranking.to_csv(OUT / f'checkpoints/{slug}_training_ranking.csv', index=False)
            weights = {'ERM': None, 'BASiC_ASAP': None if lam == 0 else bw}
            weights.update({arm: H.baseline_weights(arm, yy, None if arm=='Class-balanced' else diag) for arm in H.BASELINE_ARMS})
            predrows, metricrows, slicerows = [], [], []
            base = None
            for arm in ARMS:
                p = base.copy() if arm=='BASiC_ASAP' and lam==0 else fit(name, xx, yy, X.iloc[te], SEED+fold, weights[arm])
                if arm == 'ERM': base = p
                row = {'model': name, 'outer_fold': fold, 'arm': arm, 'n': len(te), 'events': int(y[te].sum()),
                    'threshold': threshold, 'lambda': lam, 'top_k': topk}
                row.update(H.global_metrics(y[te], p, threshold)); row.update(H.tail_metrics(y[te], p))
                alltab = H.slice_metrics(y[te], p, threshold, sm.iloc[te].reset_index(drop=True), list(sm.columns))
                selectedtab = H.slice_metrics(y[te], p, threshold, sm.iloc[te].reset_index(drop=True), selected)
                row.update(H.aggregate_slice_endpoint(alltab, 'registry')); row.update(H.aggregate_slice_endpoint(selectedtab, 'selected'))
                metricrows.append(row)
                slicerows.append(alltab.assign(model=name, outer_fold=fold, arm=arm))
                predrows.append(pd.DataFrame({'model': name, 'outer_fold': fold, 'arm': arm, 'source_row': te,
                    'profile_group': groups[te], 'y': y[te], 'probability': p, 'threshold': threshold}))
                print('ARM', slug, arm, 'AUPRC', round(row['AUPRC'], 6), flush=True)
            pd.DataFrame(metricrows).to_csv(OUT / f'checkpoints/{slug}_metrics.csv', index=False)
            pd.concat(slicerows).to_csv(OUT / f'checkpoints/{slug}_slices.csv', index=False)
            pd.concat(predrows).to_csv(OUT / f'local_audit/{slug}_predictions.csv', index=False)
            done.write_text(json.dumps({'model': name, 'outer_fold': fold, 'lambda': lam, 'top_k': topk,
                'selected_slices': selected, 'threshold': threshold, 'elapsed_seconds': time.time()-started,
                'test_training_profile_overlap': 0, 'inner_fit_validation_profile_overlap': 0,
                'selection_settings_imported': False, 'outer_assignment_sha256': digest(OUT/'local_audit/outer_fold_assignment.csv')}, indent=2), encoding='utf-8')
            print('DONE', slug, 'seconds', round(time.time()-started), 'lambda', lam, 'topk', topk, flush=True)

def summarize():
    completed = sorted((OUT/'checkpoints').glob('*_complete.json'))
    assert len(completed) == 20, f'Only {len(completed)}/20 folds complete'
    folds = pd.concat([pd.read_csv(OUT/'checkpoints'/(p.stem.replace('_complete','')+'_metrics.csv')) for p in completed], ignore_index=True)
    assert len(folds)==100
    summary = H.summarize_baselines(folds)
    folds.to_csv(OUT/'attribute_free_outer_fold_results.csv', index=False)
    summary.to_csv(OUT/'attribute_free_model_summary.csv', index=False)
    pd.concat([pd.read_csv(p) for p in (OUT/'checkpoints').glob('*_slices.csv')]).to_csv(OUT/'attribute_free_registry_slice_results.csv', index=False)
    return summary
if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action', choices=['run','summarize'])
    parser.add_argument('--models', nargs='+', default=MODELS)
    args=parser.parse_args()
    if args.action=='run': run(args.models)
    else: summarize()
