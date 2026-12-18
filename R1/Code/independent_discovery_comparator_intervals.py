"""Paired exact-profile bootstrap intervals for nested ERM comparators.

Uses saved, untouched outer-fold predictions only; it does not refit models or
repeat slice selection. These conditional intervals quantify uncertainty in
the frozen prediction comparisons.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
from sklearn.metrics import brier_score_loss

EXP = ROOT / "R1" / "Experiments" / "Independent_Discovery_v2"
OUT = EXP / "aggregate" / "comparator_bootstrap_intervals.json"
MODELS = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
ARMS = ["ERM_matched_sensitivity", "ERM_matched_specificity", "ERM_recalibrated"]
B = 200
SEED = 20261210

def point(y, p, threshold, w):
    return {
        "Brier": float(brier_score_loss(y, p, sample_weight=w)),
        "Sensitivity": float(np.sum(w * ((y == 1) & (p >= threshold))) / np.sum(w * (y == 1))),
        "Specificity": float(np.sum(w * ((y == 0) & (p < threshold))) / np.sum(w * (y == 0))),
    }

def main():
    rng = np.random.default_rng(SEED)
    result = {"replicates": B, "seed": SEED, "resampling_unit": "exact harmonized predictor profile", "interpretation": "paired intervals conditional on frozen outer-fold predictions, thresholds, and selected rules; no refitting or reselection", "models": {}}
    for model in MODELS:
        tag = model.replace(" ", "_")
        ys, groups, preds = [], [], {a: [] for a in ["ERM", *ARMS]}
        thresholds = {a: [] for a in ["ERM", *ARMS]}
        for fold in range(1, 6):
            cp = json.loads((EXP / "checkpoints" / f"{tag}_fold{fold}.json").read_text(encoding="utf-8"))
            met = {r["arm"]: r for r in cp["metrics"]}
            z = np.load(EXP / "local_predictions" / f"{tag}_fold{fold}.npz")
            ys.append(z["y"].astype(int)); groups.append(z["group"])
            preds["ERM"].append(z["erm"])
            preds["ERM_matched_sensitivity"].append(z["erm"]); preds["ERM_matched_specificity"].append(z["erm"])
            preds["ERM_recalibrated"].append(z["recalibrated"])
            for arm in thresholds: thresholds[arm].append(np.full(len(z["y"]), met[arm]["threshold"]))
        y = np.concatenate(ys); group = np.concatenate(groups)
        pred = {a: np.concatenate(v) for a, v in preds.items()}
        threshold = {a: np.concatenate(v) for a, v in thresholds.items()}
        _, inv = np.unique(group, return_inverse=True)
        ng = int(inv.max()) + 1
        vals = {a: {m: [] for m in (["Brier", "Sensitivity", "Specificity"] if a == "ERM_recalibrated" else ["Sensitivity", "Specificity"])} for a in ARMS}
        for _ in range(B):
            counts = np.bincount(rng.integers(0, ng, size=ng), minlength=ng)
            w = counts[inv].astype(float)
            base = point(y, pred["ERM"], threshold["ERM"], w)
            for arm in ARMS:
                if arm == "ERM_recalibrated":
                    current = point(y, pred[arm], threshold[arm], w)
                else:
                    current = {
                        "Sensitivity": float(np.sum(w * ((y == 1) & (pred[arm] >= threshold[arm]))) / np.sum(w * (y == 1))),
                        "Specificity": float(np.sum(w * ((y == 0) & (pred[arm] < threshold[arm]))) / np.sum(w * (y == 0))),
                    }
                for metric in current:
                    vals[arm][metric].append(current[metric] - base[metric])
        result["models"][model] = {}
        for arm in ARMS:
            result["models"][model][arm] = {
                metric: {
                    "mean_difference": float(np.mean(samples)),
                    "ci95": [float(np.quantile(samples, .025)), float(np.quantile(samples, .975))],
                }
                for metric, samples in vals[arm].items()
            }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(OUT)
    print(json.dumps(result["models"], indent=2))

if __name__ == "__main__":
    main()
