"""Reproducible, subject-blocked comparisons for two visits per participant."""

import inspect
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .cohort import clean, save, scales, scan
from .edf import read_edf
from .features import DURATION, MARKOV, QUALITY, RHYTHM, SPECTRUM, aggregate, extract

SEED = 20261020
MODELS = {
    "spectrum": SPECTRUM,
    "markov": MARKOV,
    "rhythm": RHYTHM,
    "spectrum_markov": SPECTRUM + MARKOV,
    "all_eeg": SPECTRUM + MARKOV + RHYTHM,
    "duration": DURATION,
    "qc": QUALITY,
    "spectrum_duration": SPECTRUM + DURATION,
    "rbf": SPECTRUM + MARKOV,
}


def matrix(pairs, names, mode="tasks"):
    ids = []
    rows = []
    for person, pair in pairs.items():
        visits = pair["rest" if mode == "rest" else "tasks"]
        if mode == "first":
            visits = [[r for r in t if r["task"] == "1"] for t in visits]
        valid = [
            [r["features"] for r in t if all(k in r["features"] for k in names)]
            for t in visits
        ]
        if min(map(len, valid)) < (3 if mode == "tasks" else 1):
            continue
        ids.append(person)
        rows.append([aggregate(t, names) for t in valid])
    return ids, np.asarray(rows)


def estimator(rbf=False):
    penalty = (
        {"alpha": 10.0}
        if "alpha" in inspect.signature(LogisticRegression).parameters
        else {"C": 0.1}
    )
    model = (
        SVC(C=1, kernel="rbf", gamma="scale")
        if rbf
        else LogisticRegression(max_iter=1000, **penalty)
    )
    return make_pipeline(StandardScaler(), model)


def folds(n):
    # Split subject indices before flattening the two visits.
    return list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(np.arange(n)))


def train(x, rbf=False):
    return estimator(rbf).fit(x.reshape(-1, x.shape[-1]), np.tile([0, 1], len(x)))


def predict(fit, x):
    return fit.decision_function(x.reshape(-1, x.shape[-1])).reshape(len(x), 2)


def crossfit(x, rbf=False):
    scores = np.full((len(x), 2), np.nan)
    for tr, te in folds(len(x)):
        scores[te] = predict(train(x[tr], rbf), x[te])
    assert np.isfinite(scores).all()
    return scores


def auc(s):
    # Mann-Whitney statistic, average ranks for ties. Leading axes are bootstrap draws.
    n = s.shape[-2]
    ranks = rankdata(s.reshape(*s.shape[:-2], n * 2), axis=-1)
    return (ranks[..., 1::2].sum(-1) - n * (n + 1) / 2) / n**2


def ci(v):
    return np.percentile(v, [2.5, 97.5]).tolist()


def metrics(scores, draws=2000):
    n = len(scores)
    pos = scores >= 0
    tn = int((~pos[:, 0]).sum())
    tp = int(pos[:, 1].sum())
    correct = (pos == np.array([False, True])).mean(1)
    paired = (scores[:, 1] > scores[:, 0]).astype(float) + 0.5 * (
        scores[:, 1] == scores[:, 0]
    )
    idx = np.random.default_rng(SEED).integers(0, n, (draws, n))
    return {
        "n": n,
        "auc": float(auc(scores)),
        "auc_ci": ci(auc(scores[idx])),
        "accuracy": float(correct.mean()),
        "accuracy_ci": ci(correct[idx].mean(1)),
        "sensitivity": tp / n,
        "specificity": tn / n,
        "confusion": [[tn, n - tn], [n - tp, tp]],
        "paired": float(paired.mean()),
        "paired_ci": ci(paired[idx].mean(1)),
    }


def permutation(x, observed, reps):
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(reps):
        swap = rng.integers(0, 2, len(x)).astype(bool)
        z = x.copy()
        z[swap] = z[swap, ::-1]
        values.append(float(auc(crossfit(z))))
    return {
        "draws": reps,
        "one_sided_p": (1 + sum(v >= observed for v in values)) / (1 + reps),
        "null_ci": ci(values),
    }


def export(fit, names):
    scaler, model = fit.steps[0][1], fit.steps[1][1]
    return {
        "names": names,
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": model.coef_[0].tolist(),
        "bias": float(model.intercept_[0]),
    }


def clinical(ids, matched, scores):
    rows = [
        (i, arm, a - b)
        for i, p in enumerate(ids)
        if p in matched
        for arm, a, b in [matched[p]]
        if isinstance(a, (int, float)) and isinstance(b, (int, float))
    ]
    if len(rows) < 5:
        return {"n": len(rows)}
    idx, arms, change = zip(*rows)
    delta = scores[list(idx), 1] - scores[list(idx), 0]
    rho, p = spearmanr(delta, change)
    groups = {}
    for arm in sorted(set(arms)):
        ix = np.array(arms) == arm
        subset = scores[np.array(idx)[ix]]
        groups[arm] = {
            "n": int(ix.sum()),
            "caps_drop_median": float(np.median(np.array(change)[ix])),
            "auc": float(auc(subset)),
            "accuracy": float(np.mean((subset >= 0) == [False, True])),
        }
    return {
        "n": len(rows),
        "median_drop": float(np.median(change)),
        "rho": float(rho) if np.isfinite(rho) else None,
        "p": float(p) if np.isfinite(p) else None,
        "groups": groups,
    }


def differences(x):
    delta = x[:, 1] - x[:, 0]
    return np.stack([-delta, delta], axis=1)


def paired_result(scores):
    d = scores[:, 1] - scores[:, 0]
    hit = (d > 0) + 0.5 * (d == 0)
    idx = np.random.default_rng(SEED).integers(0, len(d), (2000, len(d)))
    return {
        "n": len(d),
        "correct": int((d > 0).sum()),
        "ties": int((d == 0).sum()),
        "accuracy": float(hit.mean()),
        "ci": ci(hit[idx].mean(1)),
    }


def evaluate(pairs, matched=None, permutations=1999):
    if len(pairs) < 10:
        raise ValueError("Для протокола оценки требуется ≥10 пригодных пар.")
    results = {}
    oof = {}
    artifacts = {}
    ids, x = matrix(pairs, SPECTRUM)
    for key, names in MODELS.items():
        subjects, z = matrix(pairs, names)
        if len(subjects) < 10:
            continue
        scores = crossfit(z, key == "rbf")
        results[key] = metrics(scores)
        oof[key] = (subjects, scores)
        if key in ("spectrum", "spectrum_duration"):
            artifacts[key] = export(train(z), names)
    primary = oof["spectrum"][1]
    extras = {"paired": {}}
    for key, names in [
        ("pair_eeg", SPECTRUM),
        ("pair_time", DURATION),
        ("pair_both", SPECTRUM + DURATION),
    ]:
        _, z = matrix(pairs, names)
        diff = differences(z)
        extras["paired"][key] = paired_result(crossfit(diff))
        artifacts[key] = export(train(diff), names)
    # Sensitivity to the arbitrary random split. No selection by the best split.
    repeated = []
    for seed in range(20):
        order = np.random.default_rng(seed).permutation(len(x))
        score = crossfit(x[order])
        repeated.append(float(auc(score)))
    extras["split_auc_p0_50_100"] = np.percentile(repeated, [0, 50, 100]).tolist()
    if permutations:
        extras["permutation"] = permutation(x, results["spectrum"]["auc"], permutations)
    for mode in ("rest", "first"):
        sub, z = matrix(pairs, SPECTRUM, mode)
        if len(sub) < 10:
            continue
        results[mode] = metrics(crossfit(z))
        if mode == "first":
            artifacts[mode] = export(train(z), SPECTRUM)
        if mode == "rest":
            results["task_on_rest_subset"] = metrics(
                crossfit(x[[ids.index(p) for p in sub]])
            )
    strict = [i for i, p in enumerate(ids) if pairs[p]["strict"]]
    if len(strict) >= 10:
        results["strict"] = metrics(crossfit(x[strict]))
    years = np.array([int(pairs[p]["tasks"][0][0]["date"][:4]) for p in ids])
    latest = years == years.max()
    if latest.sum() >= 10 and (~latest).sum() >= 10:
        extras["latest_year"] = int(years.max())
        results["future"] = metrics(predict(train(x[~latest]), x[latest]))
    if matched:
        extras["clinical"] = clinical(ids, matched, primary)
    if "duration" in oof:
        _, d = matrix(pairs, DURATION)
        delta = d[:, 1, 0] - d[:, 0, 0]
        faster = int((delta < 0).sum())
        ties = int((delta == 0).sum())
        extras["duration"] = {
            "medians": np.median(d[:, :, 0], axis=0).tolist(),
            "median_change": float(np.median(delta)),
            "faster": faster,
            "ties": ties,
            "slower": int((delta > 0).sum()),
            "p": float(binomtest(faster, len(delta) - ties).pvalue)
            if ties < len(delta)
            else None,
        }
    indices = np.random.default_rng(SEED).integers(0, len(ids), (2000, len(ids)))
    for key in ("spectrum_markov", "all_eeg", "spectrum_duration"):
        if key in oof and oof[key][0] == ids:
            s = oof[key][1]
            extras["delta_" + key] = {
                "auc": float(auc(s) - auc(primary)),
                "ci": ci(auc(s[indices]) - auc(primary[indices])),
            }
    artifacts["validation"] = {
        k: results[k] for k in artifacts if k in results
    } | extras["paired"]
    return (
        {"models": results, "checks": extras},
        artifacts,
        {"ids": ids, "logits": primary.tolist()},
    )


def fixed_length(root, pairs, seconds=20):
    """Same amount of signal per task. Recheck quality after cropping."""
    cropped = {}
    for person, pair in pairs.items():
        visits = []
        for tasks in pair["tasks"]:
            good = []
            for row in tasks:
                rec = read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
                if rec.samples.shape[1] < seconds:
                    continue
                prefix = replace(
                    rec,
                    samples=rec.samples[:, :seconds],
                    clipped=rec.clipped[:, :seconds],
                )
                features = extract(prefix)
                if not features["error"]:
                    good.append(features)
            visits.append(good)
        if min(map(len, visits)) >= 3:
            cropped[person] = {"tasks": visits}
    if len(cropped) < 10:
        return {}
    ids, x = matrix(cropped, SPECTRUM)
    _, full = matrix({i: pairs[i] for i in ids}, SPECTRUM)
    return {"prefix": metrics(crossfit(x)), "full_same_people": metrics(crossfit(full))}


def run(root, output, workbook=None, permutations=1999):
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    records = scan(root)
    pairs, audit = clean(records)
    save(out / "manifest.json", records)
    matched = None
    if workbook:
        matched, audit["scales"] = scales(workbook, {r["person"] for r in records})
    with threadpool_limits(limits=1):
        results, weights, oof = evaluate(pairs, matched, permutations)
        results["checks"]["fixed_20s"] = fixed_length(root, pairs)
    results["audit"] = audit
    save(out / "results.json", results)
    save(out / "oof.json", oof)
    save(out / "model.json", weights)
    return results
