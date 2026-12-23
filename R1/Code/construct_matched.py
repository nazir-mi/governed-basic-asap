from __future__ import annotations

import hashlib
import json
import sys
import time
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2] / "basic_slice_prem"


import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


DATA = PROJECT_ROOT / "Data" / "Raw" / "triage_cleaned_working.csv"
SEED = 20260828
N_BOOT = 400
GLOBAL_AUPRC_MARGIN = 0.005
GLOBAL_BRIER_MARGIN = 0.010
MIN_SLICE_N = 50
MIN_SLICE_EVENTS = 10
TAIL_LEVELS = (0.80, 0.90, 0.95)
MODELS = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
BASELINE_ARMS = ["Class-balanced", "Focal-style", "CVaR-DRO"]

FEATURES = [
    "age", "bp_diastole", "bp_systolic", "heart_rate", "respiratory_rate",
    "spo2", "temperature_c", "abdominal_pain", "chest_pain", "back_pain",
    "headache", "other_pain", "cardiovascular_history", "dm", "ckd",
]


def binary(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(0).gt(0).astype("int8")


def transport(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age"] = pd.to_numeric(df.age, errors="coerce")
    out["bp_diastole"] = pd.to_numeric(df.bp_diastole, errors="coerce")
    out["bp_systolic"] = pd.to_numeric(df.bp_systolic, errors="coerce")
    out["heart_rate"] = pd.to_numeric(df.heart_rate_final, errors="coerce")
    out["respiratory_rate"] = pd.to_numeric(df.respiratory, errors="coerce")
    out["spo2"] = pd.to_numeric(df.spo2, errors="coerce")
    t = pd.to_numeric(df.temperature, errors="coerce")
    out["temperature_c"] = np.where(t.gt(60), (t - 32) * 5 / 9, t)
    for c in ["abdominal_pain", "chest_pain", "back_pain", "headache", "dm", "ckd"]:
        out[c] = binary(df[c])
    other = ["arm_pain", "breast_pain", "dental_pain", "ear_pain", "eye_pain", "pelvic_pain", "unclassified"]
    out["other_pain"] = pd.concat([binary(df[c]) for c in other], axis=1).max(axis=1).astype("int8")
    out["cardiovascular_history"] = np.maximum(binary(df.htn), binary(df.chd))
    return out[FEATURES]


def profile_groups(df: pd.DataFrame) -> np.ndarray:
    z = df.copy()
    for c in z:
        z[c] = pd.to_numeric(z[c], errors="coerce").round(6).fillna(-999999)
    return pd.util.hash_pandas_object(z, index=False).astype("uint64").to_numpy()


def group_fold(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    g = np.asarray(groups, dtype="uint64")
    mixed = (g ^ np.uint64(seed)) * np.uint64(11400714819323198485)
    return (mixed % np.uint64(n_folds)).astype("int8")


def model_factory(name: str, seed: int) -> Pipeline:
    if name == "Logistic Regression":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, solver="lbfgs", random_state=seed)),
        ])
    if name == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=180, max_depth=14, min_samples_leaf=20,
            max_features="sqrt", n_jobs=3, random_state=seed,
        )
    elif name == "XGBoost":
        model = XGBClassifier(
            n_estimators=180, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=10, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss", n_jobs=3,
            random_state=seed,
        )
    elif name == "LightGBM":
        model = LGBMClassifier(
            n_estimators=180, learning_rate=0.05, num_leaves=31,
            min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, n_jobs=3, random_state=seed, verbosity=-1,
        )
    else:
        raise KeyError(name)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def fit_predict(name: str, Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame,
                seed: int, weights: np.ndarray | None = None) -> np.ndarray:
    model = model_factory(name, seed)
    kwargs = {} if weights is None else {"model__sample_weight": weights}
    model.fit(Xtr, ytr, **kwargs)
    return model.predict_proba(Xte)[:, 1]


def global_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pred = p >= threshold
    tn = ((y == 0) & ~pred).sum()
    fp = ((y == 0) & pred).sum()
    return {
        "AUROC": roc_auc_score(y, p),
        "AUPRC": average_precision_score(y, p),
        "Brier": brier_score_loss(y, p),
        "Sensitivity": recall_score(y, pred, zero_division=0),
        "Specificity": tn / max(tn + fp, 1),
        "PPV": precision_score(y, pred, zero_division=0),
    }


def tail_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    out = {}
    for q in TAIL_LEVELS:
        cutoff = np.quantile(loss, q)
        tail = loss >= cutoff
        out[f"CVaR_{int(round((1-q)*100)):02d}pct"] = float(loss[tail].mean())
    k = max(1, int(np.ceil(0.10 * len(loss))))
    worst = np.argpartition(loss, -k)[-k:]
    out["worst10_loss_share"] = float(loss[worst].sum() / loss.sum())
    out["mean_logloss"] = float(loss.mean())
    return out


def candidate_library(X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[str, str] | None]]:
    singles = pd.DataFrame(index=X.index)
    singles["young"] = X.age.lt(40)
    singles["older"] = X.age.ge(65)
    singles["tachycardia"] = X.heart_rate.gt(100)
    singles["tachypnea"] = X.respiratory_rate.gt(20)
    singles["hypoxia"] = X.spo2.lt(95)
    singles["abdominal_pain"] = X.abdominal_pain.eq(1)
    singles["chest_pain"] = X.chest_pain.eq(1)
    singles["back_pain"] = X.back_pain.eq(1)
    singles["other_pain"] = X.other_pain.eq(1)
    singles["cardiovascular_history"] = X.cardiovascular_history.eq(1)
    singles["diabetes"] = X.dm.eq(1)
    singles["ckd"] = X.ckd.eq(1)
    masks = singles.astype("int8")
    lineage: dict[str, tuple[str, str] | None] = {c: None for c in masks.columns}
    for a, b in combinations(singles.columns, 2):
        name = f"{a}_AND_{b}"
        masks[name] = (singles[a] & singles[b]).astype("int8")
        lineage[name] = (a, b)
    return masks, lineage


def discover_candidates(y: np.ndarray, p: np.ndarray, masks: pd.DataFrame) -> pd.DataFrame:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    rows = []
    for name in masks.columns:
        m = masks[name].to_numpy(bool)
        if m.sum() < 50 or y[m].sum() < 10 or np.unique(y[m]).size < 2:
            continue
        rows.append({"candidate": name, "n": int(m.sum()), "events": int(y[m].sum()),
                     "loss_lift": float(loss[m].mean() - loss.mean()),
                     "AUPRC": average_precision_score(y[m], p[m]),
                     "Brier": brier_score_loss(y[m], p[m])})
    return pd.DataFrame(rows).sort_values(["loss_lift", "n"], ascending=[False, False]).reset_index(drop=True)


def run_synthetic(raw: pd.DataFrame, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    masks, _ = candidate_library(X)
    scenarios = {
        "young_AND_abdominal_pain": masks["young_AND_abdominal_pain"].to_numpy(bool),
        "older_AND_diabetes": masks["older_AND_diabetes"].to_numpy(bool),
        "chest_pain_AND_cardiovascular_history": masks["chest_pain_AND_cardiovascular_history"].to_numpy(bool),
    }
    outer = group_fold(groups, 5, SEED)
    test = np.flatnonzero(outer == 0)
    remain = np.flatnonzero(outer != 0)
    inner = group_fold(groups[remain], 5, SEED + 1)
    validation = remain[inner == 0]
    fit_base = remain[inner != 0]
    rng = np.random.default_rng(SEED)
    rows = []
    for si, (scenario, hidden) in enumerate(scenarios.items()):
        hidden_positive_fit = fit_base[hidden[fit_base] & (y[fit_base] == 1)]
        remove = rng.choice(hidden_positive_fit, size=int(0.80 * len(hidden_positive_fit)), replace=False)
        fit = np.setdiff1d(fit_base, remove, assume_unique=False)
        for mi, name in enumerate(MODELS):
            p_val = fit_predict(name, X.iloc[fit], y[fit], X.iloc[validation], SEED + 10000 + si * 100 + mi)
            ranking = discover_candidates(y[validation], p_val, masks.iloc[validation].reset_index(drop=True))
            selected = ranking.head(3).candidate.tolist()
            exact_rank_series = ranking.index[ranking.candidate.eq(scenario)]
            exact_rank = int(exact_rank_series[0] + 1) if len(exact_rank_series) else np.nan
            best_name, best_jaccard = None, -1.0
            hv = hidden[validation]
            for cand in ranking.head(20).candidate:
                cm = masks.iloc[validation][cand].to_numpy(bool)
                union = np.logical_or(hv, cm).sum()
                jac = np.logical_and(hv, cm).sum() / max(union, 1)
                if jac > best_jaccard:
                    best_name, best_jaccard = cand, jac
            weights = np.ones(len(fit), dtype=float)
            for cand in selected:
                cm = masks.iloc[fit][cand].to_numpy(bool)
                weights[cm & (y[fit] == 1)] += 2.0
            weights = np.clip(weights, 1, 5)
            p0 = fit_predict(name, X.iloc[fit], y[fit], X.iloc[test], SEED + 20000 + si * 100 + mi)
            p1 = fit_predict(name, X.iloc[fit], y[fit], X.iloc[test], SEED + 20000 + si * 100 + mi, weights)
            hm = hidden[test]
            for arm, p in [("Underrepresented_ERM", p0), ("Discovered_repair", p1)]:
                row = {
                    "scenario": scenario, "model": name, "arm": arm,
                    "train_rows_after_underrepresentation": len(fit),
                    "removed_hidden_positive_rows": len(remove),
                    "test_rows": len(test), "hidden_test_n": int(hm.sum()),
                    "hidden_test_events": int(y[test][hm].sum()),
                    "exact_hidden_rule_rank": exact_rank,
                    "exact_recovered_top10": bool(exact_rank <= 10) if np.isfinite(exact_rank) else False,
                    "best_top20_candidate": best_name, "best_top20_jaccard": best_jaccard,
                    "selected_candidates": "|".join(selected),
                }
                gm = global_metrics(y[test], p, 0.5)
                hm_metrics = global_metrics(y[test][hm], p[hm], 0.5)
                row.update({f"global_{k}": v for k, v in gm.items()})
                row.update({f"hidden_{k}": v for k, v in hm_metrics.items()})
                row.update({f"global_{k}": v for k, v in tail_metrics(y[test], p).items()})
                rows.append(row)
            print("SYNTHETIC", scenario, name, "rank", exact_rank, flush=True)
    out = pd.DataFrame(rows)
    base = out[out.arm.eq("Underrepresented_ERM")].set_index(["scenario", "model"])
    for metric in ["hidden_AUPRC", "hidden_Brier", "hidden_Sensitivity", "global_AUPRC", "global_Brier", "global_CVaR_10pct"]:
        out[f"delta_{metric}"] = out.apply(lambda r: r[metric] - base.loc[(r.scenario, r.model), metric], axis=1)
    out["repair_success"] = (
        out.arm.eq("Discovered_repair")
        & out.delta_hidden_AUPRC.gt(0)
        & out.delta_global_AUPRC.ge(-GLOBAL_AUPRC_MARGIN)
        & out.delta_global_Brier.le(GLOBAL_BRIER_MARGIN)
    )
    return out



if __name__=='__main__':
    raw=pd.read_csv(DATA,low_memory=False)
    X=transport(raw)
    out=run_synthetic(raw,X,raw.y.to_numpy(int),profile_groups(X))
    dest = Path(__file__).resolve().parents[1] / 'Experiments'
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / 'construct_matched.csv', index=False)
    print(out[out.arm=='Discovered_repair'].groupby('model')[['exact_recovered_top10','repair_success']].sum())
