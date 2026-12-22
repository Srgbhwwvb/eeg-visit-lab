"""One fixed-length task, using EEG only. Folds and weights are per participant."""

from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from .edf import CHANNELS
from .features import SPECTRUM, extract
from .study import SEED, ci, folds

SECONDS = 20
LAGS = (1, 2, 4, 8, 16, 32)
NAMES = SPECTRUM + [
    f"{ch} · {stat}, шаг {lag} отсч."
    for ch in CHANNELS
    for lag in LAGS
    for stat in ("изменчивость", "кривизна")
]


def fixed_features(rec):
    """Fixed temporal filters, computed independently within clean seconds."""
    if rec.samples.shape[1] < SECONDS:
        return None
    r = replace(rec, samples=rec.samples[:, :SECONDS], clipped=rec.clipped[:, :SECONDS])
    item = extract(r, True)
    if item["error"]:
        return None
    vector = [item["features"][name] for name in SPECTRUM]
    for x, mask in zip(r.samples, item["valid"]):
        clean = x[mask]
        if not len(clean):
            vector.extend([np.nan] * 2 * len(LAGS))
            continue
        scale = clean.std(-1) + 1e-8
        for lag in LAGS:
            dx = clean[:, lag:] - clean[:, :-lag]
            ddx = dx[:, lag:] - dx[:, :-lag]
            vector.extend(
                np.log(
                    [
                        np.median(dx.std(-1) / scale) + 1e-8,
                        np.median(ddx.std(-1) / scale) + 1e-8,
                    ]
                )
            )
    return np.array(vector)


def fit(x, y, weights, dim):
    """Weighted ridge regression, total training weight 1 per participant per visit."""
    x = x[:, :dim]
    median = (
        np.nanmedian(x, 0)
        if np.isfinite(x).all()
        else np.array(
            [np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T]
        )
    )
    x = np.where(np.isfinite(x), x, median)
    center = np.average(x, 0, weights)
    scale = np.maximum(1e-6, np.sqrt(np.average((x - center) ** 2, 0, weights)))
    z = np.clip((x - center) / scale, -4, 4)
    bias = np.average(z, 0, weights)
    z -= bias
    coef = np.linalg.solve(
        (z.T * weights) @ z + 5 * dim * np.eye(dim), z.T @ (weights * y)
    )
    return {
        "names": NAMES[:dim],
        "median": median.tolist(),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": coef.tolist(),
        "bias": float(-bias @ coef),
    }


def apply(model, x):
    x = np.asarray(x)[..., : len(model["names"])]
    z = np.where(np.isfinite(x), x, model["median"])
    z = np.clip((z - model["center"]) / model["scale"], -4, 4)
    return z * model["weights"]


def evaluate(rows, heldout=None):
    # rows = list by person, then by visit, then (table number, vector).
    rows = [p for p in rows if all(p)]
    if len(rows) < 10:
        raise ValueError("Недостаточно пар с пригодными короткими фрагментами.")
    index = []
    features = []
    for i, person in enumerate(rows):
        for j, tasks in enumerate(person):
            for number, x in tasks:
                index.append((i, j, number, 1 / len(tasks)))
                features.append(x)
    pid, v, task, w = np.array(index).T
    pid = pid.astype(int)
    y = v * 2 - 1
    x = np.array(features)
    report = {"people": len(rows), "records": len(x)}
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(rows), (4000, len(rows)))
    with threadpool_limits(1):
        for name, dim in (("spectrum", len(SPECTRUM)), ("patterns", len(NAMES))):
            scores = np.full(len(x), np.nan)
            for a, b in folds(len(rows)):
                tr = np.isin(pid, a)
                te = np.isin(pid, b)
                model = fit(x[tr], y[tr], w[tr], dim)
                if name == "patterns" and heldout is not None:
                    heldout.append(model)
                scores[te] = apply(model, x[te]).sum(-1) + model["bias"]
            assert np.isfinite(scores).all()
            ok = (scores >= 0) == v
            hit = np.bincount(pid, weights=w * ok) / 2
            report[name] = {
                "n": len(rows),
                "accuracy": float(hit.mean()),
                "accuracy_ci": ci(hit[sample].mean(1)),
                "specificity": float((w * ok * (v == 0)).sum() / len(rows)),
                "sensitivity": float((w * ok * (v == 1)).sum() / len(rows)),
                "correct": int(ok.sum()),
                "per_table": {
                    str(i): [int(ok[task == i].sum()), int((task == i).sum())]
                    for i in range(1, 6)
                },
            }
            if name == "spectrum":
                baseline = hit
            else:
                report[name].update(
                    delta=float((hit - baseline).mean()),
                    delta_ci=ci((hit - baseline)[sample].mean(1)),
                )
        model = fit(x, y, w, len(NAMES))
        model["validation"] = report["patterns"]
    return report, model
