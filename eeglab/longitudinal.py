"""Exploratory change prediction and within-visit stability on unseen people."""

import numpy as np
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from .benchmark import standardized
from .features import SPECTRUM, aggregate
from .study import SEED, ci, folds, matrix, train


def change_predictions(x, y):
    """Estimate CAPS decreases from comparable pairs. No CAPS enters as a predictor."""
    target = y[:, 0] - y[:, 1]
    result = {
        name: np.zeros(len(y))
        for name in ("median", "unchanged", "baseline", "shape", "behavior", "pauses")
    }
    with threadpool_limits(1):
        for tr, te in folds(len(y)):
            result["median"][te] = np.median(target[tr])
            for name in ("baseline", "shape", "behavior", "pauses"):
                a, b = standardized(x[name], tr, te)
                a = a[1::2] - a[::2]
                b = b[1::2] - b[::2]
                center = a.mean(0)
                a = a - center
                mean = target[tr].mean()
                w = np.linalg.solve(
                    a.T @ a + 5 * a.shape[1] * np.eye(a.shape[1]),
                    a.T @ (target[tr] - mean),
                )
                result[name][te] = mean + (b - center) @ w
    result["protocol"] = (result["behavior"] + result["pauses"]) / 2
    result["combined"] = (result["protocol"] + result["baseline"]) / 2
    return result


def evaluate_change(x, y):
    target = y[:, 0] - y[:, 1]
    scores = change_predictions(x, y)
    draws = np.random.default_rng(SEED).integers(0, len(y), (3000, len(y)))
    ref = np.abs(scores["median"] - target)
    out = {}
    for name, p in scores.items():
        err = abs(p - target)
        rho = (
            spearmanr(p, target).statistic
            if np.ptp(target) > 0 and np.ptp(p) > 0
            else None
        )
        out[name] = {
            "mae": float(err.mean()),
            "mae_ci": ci(err[draws].mean(1)),
            "delta_mae": float((err - ref).mean()),
            "delta_ci": ci((err - ref)[draws].mean(1)),
            "rho": float(rho) if rho is not None else None,
            "correct_decrease": int(((p > 0) & (target > 0)).sum()),
            "correct_increase": int(((p < 0) & (target < 0)).sum()),
            "predicted_increase": int((p < 0).sum()),
        }
    return out


def stability(pairs):
    """Do two disjoint subsets of the same visit agree on the score direction?"""
    people, full = matrix(pairs, SPECTRUM)
    subset = {}
    for i, person in enumerate(people):
        tasks = pairs[person]["tasks"]
        if not all({r["task"] for r in t} == set("12345") for t in tasks):
            continue
        subset[i] = np.array(
            [
                [
                    aggregate(
                        [r["features"] for r in t if r["task"] in group], SPECTRUM
                    )
                    for group in ("15", "24")
                ]
                for t in tasks
            ]
        )
    if not subset:
        return {"n": 0}
    out = []
    with threadpool_limits(1):
        for tr, te in folds(len(people)):
            data = [subset[i] for i in te if i in subset]
            if data:
                m = train(full[tr])
                scores = m.decision_function(np.stack(data).reshape(-1, len(SPECTRUM)))
                out.extend(scores.reshape(-1, 2, 2))
    arr = np.stack(out)
    change = arr[:, 1] - arr[:, 0]
    agree = change[:, 0] * change[:, 1] > 0
    draws = np.random.default_rng(SEED).integers(0, len(agree), (3000, len(agree)))
    return {
        "n": len(agree),
        "same_direction": int(agree.sum()),
        "ci": ci(agree[draws].mean(1)),
        "within_class_disagreements": int(
            ((arr[:, :, 0] >= 0) != (arr[:, :, 1] >= 0)).sum()
        ),
        "median_within_gap": float(np.median(abs(arr[:, :, 0] - arr[:, :, 1]))),
        "median_between_gap": float(np.median(abs(change))),
    }
