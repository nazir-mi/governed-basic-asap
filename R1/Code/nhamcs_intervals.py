"""Recompute the NHAMCS paired profile intervals from frozen predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

MODELS = ("Logistic Regression", "Random Forest", "XGBoost", "LightGBM")
ARMS = ("ERM", "BASiC_ASAP")


def calibration(y, p, weights):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(x, y, sample_weight=weights)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def ap_function(y, p):
    # Reuse each arm's score order. Evaluate precision only at the ends of ties.
    order = np.argsort(-p)
    end = np.r_[np.flatnonzero(np.diff(p[order])), len(order) - 1]
    labels = y[order]

    def evaluate(weights):
        w = weights[order]
        tp = np.cumsum(w * labels)[end]
        return np.sum(np.diff(tp, prepend=0) * tp / np.maximum(1, np.cumsum(w)[end])) / tp[-1]
    return evaluate


def estimates(y, p, q, w):
    diff = average_precision_score(y, q, sample_weight=w) - average_precision_score(y, p, sample_weight=w)
    return (*calibration(y, p, w), *calibration(y, q, w), diff)


def run(path, out):
    columns = ["model", "arm", "source_row", "profile_group", "y", "probability"]
    data = pd.read_csv(path, usecols=columns)
    if (data.isna().any().any() or set(data.model) != set(MODELS)
            or set(data.arm) != set(ARMS) or not data.probability.between(0, 1).all()
            or set(data.y) != {0, 1} or data.duplicated(columns[:3]).any()):
        raise ValueError("Check model names, arms, encounter keys, outcomes and probabilities.")
    results, precision = [], []
    base = None
    for i, model in enumerate(MODELS):
        a, b = [data[(data.model == model) & (data.arm == arm)].sort_values("source_row") for arm in ARMS]
        keys = columns[2:5]
        paired = a[keys].to_numpy()
        if (len(a) != 12598 or not np.array_equal(paired, b[keys].to_numpy())
                or (base is not None and not np.array_equal(base, paired))):
            raise ValueError("All arms and models must use the same 12,598 encounters, profiles and labels.")
        base = paired
        y = a.y.to_numpy()
        p, q = a.probability.to_numpy(), b.probability.to_numpy()
        _, idx = np.unique(a.profile_group.to_numpy(), return_inverse=True)
        n = idx.max() + 1
        rng = np.random.default_rng(20261220 + i)
        f, g = ap_function(y, p), ap_function(y, q)
        observed = estimates(y, p, q, None)
        boot, diffs = [], []
        for j in range(5000):
            w = np.bincount(rng.integers(0, n, n), minlength=n)[idx]
            diffs.append(g(w) - f(w))
            if j < 500:
                boot.append(estimates(y, p, q, w))
        boot = np.asarray(boot)
        np.testing.assert_allclose(boot[:, 4], diffs[:500], rtol=0, atol=1e-12)
        for j, metric in enumerate(("ERM_intercept", "ERM_slope", "repair_intercept", "repair_slope", "delta_AP")):
            results.append([model, metric, observed[j], *np.quantile(boot[:, j], [.025, .975]), 500, n])
        for count in (500, 5000):
            precision.append([model, count, *np.quantile(diffs[:count], [.025, .975])])
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results, columns=["model", "metric", "estimate", "low", "high", "B", "profiles"]).to_csv(
        out / "nhamcs_paired.csv", index=False)
    pd.DataFrame(precision, columns=["model", "B", "low", "high"]).to_csv(out / "nhamcs_precision.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, default=Path("Experiments/NHAMCS"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.predictions, args.out)
