"""Exploratory continuous CAPS prediction. No diagnosis or clinical cutoffs."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from .benchmark import standardized
from .longitudinal import evaluate_change
from .study import SEED, ci, folds


def _ridge(x, y, tr, te):
    a, b = standardized(x, tr, te)
    # Normalize for dimension so that each feature bank has comparable shrinkage.
    a /= np.sqrt(a.shape[1])
    b /= np.sqrt(b.shape[1])
    y = y[tr].reshape(-1)
    w = np.linalg.solve(a @ a.T + 5 * np.eye(len(a)), y - y.mean())
    return (y.mean() + b @ a.T @ w).reshape(-1, 2)


def describe(y):
    before, after = y.T
    return {
        "n": len(y),
        "before": np.percentile(before, [0, 25, 50, 75, 100]).tolist(),
        "after": np.percentile(after, [0, 25, 50, 75, 100]).tolist(),
        "lower": int((after < before).sum()),
        "higher": int((after > before).sum()),
        "equal": int((after == before).sum()),
        "at_least_baseline_median": int((after >= np.median(before)).sum()),
        "above_80": int((y > 80).sum()),
        "median_change": float(np.median(before - after)),
    }


def _auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None


def _tail_ci(tails, p, draws):
    # Resample participants with both visits. Ties count as half a success.
    high, low = tails > 0, tails < 0
    if not high.any() or not low.any():
        return None
    ids = np.broadcast_to(np.arange(len(p))[:, None], p.shape)
    weights = np.zeros((len(draws), len(p)), dtype=int)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    h, l = weights[:, ids[high]], weights[:, ids[low]]
    wins = 0.5 + 0.5 * np.sign(p[high][:, None] - p[low][None, :])
    denominator = h.sum(1) * l.sum(1)
    valid = denominator > 0
    if not valid.any():
        return None
    with threadpool_limits(1):
        return ci(((h @ wins) * l).sum(1)[valid] / denominator[valid])


def evaluate_caps(blocks, pairs, matched):
    rows = [
        (i, a, b)
        for i, p in enumerate(pairs)
        if p in matched
        for _, a, b in [matched[p]]
        if all(type(v) in (float, int) and np.isfinite(v) for v in (a, b))
    ]
    if len(rows) < 10:
        return {"n": len(rows)}
    idx, a, b = zip(*rows)
    y = np.column_stack([a, b]).astype(float)
    names = ["baseline", "shape", "absolute", "phase", "behavior", "pauses"]
    x = {name: blocks[name][list(idx)] for name in names}
    predictions = {
        name: np.zeros_like(y)
        for name in names + ["median", "eeg", "protocol", "combined"]
    }
    tails = np.zeros_like(y)
    cutoffs = []
    with threadpool_limits(1):
        for tr, te in folds(len(y)):
            q1, q3 = np.percentile(y[tr], [25, 75])
            cutoffs.append([float(q1), float(q3)])
            if q3 > q1:
                tails[te] = (y[te] >= q3).astype(int) - (y[te] <= q1).astype(int)
            predictions["median"][te] = np.median(y[tr])
            for name in names:
                predictions[name][te] = _ridge(x[name], y, tr, te)
        predictions["eeg"] = sum(predictions[k] for k in names[:4]) / 4
        predictions["protocol"] = (predictions["behavior"] + predictions["pauses"]) / 2
        predictions["combined"] = (predictions["protocol"] + predictions["eeg"]) / 2
    valid = tails != 0
    draws = np.random.default_rng(SEED).integers(0, len(y), (3000, len(y)))
    result = describe(y)
    result["change"] = evaluate_change(x, y)
    result.update(
        cutoffs=cutoffs,
        low=int((tails < 0).sum()),
        high=int((tails > 0).sum()),
        omitted=int((~valid).sum()),
        tail_people=int(valid.any(1).sum()),
        models={},
    )
    # Counterfactual upper/lower labels obtained solely from true visit order.
    proxy = np.broadcast_to(np.array([1.0, 0.0]), y.shape)
    result["visit_as_proxy"] = {
        "tail_auc": _auc(tails[valid] > 0, proxy[valid]),
        "tail_auc_ci": _tail_ci(tails, proxy, draws),
        "low_before": int((tails[:, 0] < 0).sum()),
        "high_after": int((tails[:, 1] > 0).sum()),
        "correct": int(((proxy[valid] > 0) == (tails[valid] > 0)).sum()),
    }
    ref = np.abs(y - predictions["median"]).mean(1)
    for k, p in predictions.items():
        err = abs(y - p).mean(1)
        rho = (
            spearmanr(y.ravel(), p.ravel()).statistic
            if np.ptp(p) > 0 and np.ptp(y) > 0
            else np.nan
        )
        result["models"][k] = {
            "mae": float(err.mean()),
            "mae_ci": ci(err[draws].mean(1)),
            "delta_mae": float((err - ref).mean()),
            "delta_mae_ci": ci((err - ref)[draws].mean(1)),
            "rho": float(rho) if np.isfinite(rho) else None,
            "tail_auc": _auc(tails[valid] > 0, p[valid]),
            "tail_auc_ci": _tail_ci(tails, p, draws),
            "within_visit_auc": [
                _auc(tails[:, v][valid[:, v]] > 0, p[:, v][valid[:, v]]) for v in (0, 1)
            ],
        }
    return result
