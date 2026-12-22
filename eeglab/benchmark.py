"""Model selection on inner folds only, keeping both visits together at every stage."""

from collections import Counter

import numpy as np
from scipy.linalg import solve
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .extended import summarize
from .study import SEED, auc, ci, metrics, predict, train

MAIN = (
    "baseline",
    "absolute",
    "relative",
    "fine",
    "shape",
    "coupling",
    "covariance",
    "dynamics",
    "across",
    "markov",
    "rhythm",
)
REST = (
    "baseline",
    "relative",
    "fine",
    "absolute",
    "coupling",
    "covariance",
    "dynamics",
)
RIDGE = (0.3, 5.0)


def standardized(x, tr, te, *, parameters=False):
    a = x[tr].reshape(2 * len(tr), -1)
    b = x[te].reshape(2 * len(te), x.shape[-1])
    median = np.nan_to_num(summarize(a))
    a = np.where(np.isfinite(a), a, median)
    b = np.where(np.isfinite(b), b, median)
    # Robust clipping fitted without access to the test participants.
    mad = 1.4826 * np.median(np.abs(a - median), axis=0)
    scale = np.where(mad > 1e-8, mad, np.maximum(a.std(0), 1e-8))
    a = np.clip((a - median) / scale, -4, 4)
    b = np.clip((b - median) / scale, -4, 4)
    center = a.mean(0)
    std = np.maximum(a.std(0), 0.1)
    if parameters:
        return (a - center) / std, {
            "median": median.tolist(),
            "mad": scale.tolist(),
            "center": center.tolist(),
            "std": std.tolist(),
        }
    return (a - center) / std, (b - center) / std


def kernels(a, b):
    # Return K[train,train] and K[test,train] for two degrees of nonlinearity.
    linear = a @ a.T / a.shape[1]
    test = b @ a.T / a.shape[1]
    yield "linear", linear, test
    norm = linear.diagonal()
    dist = norm[:, None] + norm - 2 * linear
    cross = (b * b).mean(1)[:, None] + norm - 2 * test
    yield "rbf", np.exp(-0.5 * dist), np.exp(-0.5 * cross)


def fit_kernel(K, H, penalty, paired=False):
    # Center in training feature space. The labels are balanced by construction.
    center = K.mean(0)

    def center_kernel(k):
        return k - center - k.mean(1, keepdims=True) + center.mean()

    K, H = center_kernel(K), center_kernel(H)
    if paired:
        # Antisymmetric kernel on within-person differences; one independent row per person.
        D = K[:, 1::2] - K[:, ::2]
        K = D[1::2] - D[::2]
        H = H[:, 1::2] - H[:, ::2]
        H = H[1::2] - H[::2]
        y = np.ones(len(K))
    else:
        y = np.tile([-1.0, 1.0], len(K) // 2)
    coef = solve(K + penalty * np.eye(len(K)), y, assume_a="pos", check_finite=False)
    score = H @ coef
    # Equalize train-score scales before mixing models from different folds.
    score /= max(np.sqrt(np.mean((K @ coef) ** 2)), 1e-8)
    if paired:
        return np.stack([-score, score], axis=1)
    return score.reshape(-1, 2)


def candidates(blocks, names, tr, te, paired):
    out = {}
    base = blocks["baseline"]
    if paired:
        delta = base[:, 1] - base[:, 0]
        base = np.stack([-delta, delta], axis=1)
    out["original"] = predict(train(base[tr]), base[te])
    sums = {}
    for name in names:
        a, b = standardized(blocks[name], tr, te)
        for label, K, H in kernels(a, b):
            if label not in sums:
                sums[label] = [np.zeros_like(K), np.zeros_like(H)]
            sums[label][0] += K / len(names)
            sums[label][1] += H / len(names)
            for penalty in RIDGE:
                out[f"{name}/{label}/{penalty}"] = fit_kernel(K, H, penalty, paired)
    for label, (K, H) in sums.items():
        for penalty in RIDGE:
            out[f"pooled/{label}/{penalty}"] = fit_kernel(K, H, penalty, paired)
    return out


def objective(scores, paired):
    if not paired:
        return auc(scores)
    return np.mean(np.sign(scores[..., 1] - scores[..., 0]), axis=-1) * 0.5 + 0.5


def nested_fold(blocks, names, tr, te, paired, seed):
    """No outer test value or outcome enters the model/weight selection."""
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    kf = KFold(n_splits=4, shuffle=True, random_state=seed)
    inner = {}
    for a, b in kf.split(tr):
        pred = candidates(blocks, names, tr[a], tr[b], paired)
        for k, v in pred.items():
            if k not in inner:
                inner[k] = np.zeros((len(tr), 2))
            inner[k][b] = v
    keys = list(inner)
    utility = objective(np.stack(list(inner.values())), paired)
    best = int(np.argmax(utility))
    # A softer alternative to picking the single winner. Temperature fixed in advance.
    weights = np.exp((utility - utility.max()) / 0.04)
    weights /= weights.sum()
    outer = candidates(blocks, names, tr, te, paired)
    predictions = np.stack([outer[k] for k in keys])
    outer["nested_best"] = predictions[best]
    outer["nested_mix"] = np.tensordot(weights, predictions, axes=1)
    return outer, keys[best]


def crossvalidate(blocks, names, idx, paired=False, seed=SEED):
    out = {}
    choice = []
    for f, (a, b) in enumerate(
        KFold(n_splits=5, shuffle=True, random_state=seed).split(idx)
    ):
        fold, best = nested_fold(blocks, names, idx[a], idx[b], paired, seed + f + 1)
        choice.append(best)
        for key, pred in fold.items():
            if key not in out:
                out[key] = np.zeros((len(idx), 2))
            out[key][b] = pred
    return out, choice


def compare(scores, ref, paired):
    idx = np.random.default_rng(SEED).integers(0, len(scores), (2000, len(scores)))
    if paired:
        correct = 0.5 + 0.5 * np.sign(scores[:, 1] - scores[:, 0])
        base = 0.5 + 0.5 * np.sign(ref[:, 1] - ref[:, 0])
        return {
            "n": len(scores),
            "accuracy": float(correct.mean()),
            "ci": ci(correct[idx].mean(1)),
            "delta": float((correct - base).mean()),
            "delta_ci": ci((correct - base)[idx].mean(1)),
        }
    res = metrics(scores)
    delta = (scores >= 0) == [False, True]
    base = (ref >= 0) == [False, True]
    diff = delta.mean(1) - base.mean(1)
    res.update(
        delta=float(auc(scores) - auc(ref)),
        delta_ci=ci(auc(scores[idx]) - auc(ref[idx])),
        delta_accuracy=float(diff.mean()),
        delta_accuracy_ci=ci(diff[idx].mean(1)),
    )
    return res


def summarize_run(blocks, names, idx, paired=False, seed=SEED):
    predictions, choices = crossvalidate(blocks, names, idx, paired, seed)
    selected = [
        "original",
        "nested_best",
        "nested_mix",
        "pooled/linear/5.0",
        "pooled/rbf/5.0",
    ]
    result = {
        k: compare(predictions[k], predictions["original"], paired) for k in selected
    }
    result["inner_winners"] = dict(Counter(choices))
    result["screen"] = {
        k: [float(objective(s, paired)), float(np.mean((s >= 0) == [False, True]))]
        for k, s in predictions.items()
        if k not in selected
    }
    return result


def cohorts(blocks, pairs):
    idx = np.arange(len(pairs))
    yield "eeg", MAIN, idx
    yield "with_time", MAIN + ("behavior", "time"), idx
    if "pauses" in blocks:
        yield "with_protocol", MAIN + ("behavior", "time", "pauses"), idx
    yield (
        "strict",
        MAIN,
        np.array([i for i, p in enumerate(pairs.values()) if p["strict"]], int),
    )
    if "change_baseline" in blocks:
        complete = np.isfinite(blocks["change_baseline"]).all((1, 2))
        yield "rest", REST + tuple("change_" + k for k in REST), idx[complete]


def benchmark(blocks, pairs):
    with threadpool_limits(limits=1):
        for label, names, idx in cohorts(blocks, pairs):
            if len(idx) < 10:
                continue
            for paired in (False, True):
                key = label + ("_pair" if paired else "")
                yield key, summarize_run(blocks, names, idx, paired)
