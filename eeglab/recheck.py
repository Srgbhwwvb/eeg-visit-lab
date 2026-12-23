"""Additional subject-held-out EEG experiments. This module never exports raw features."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from .benchmark import compare, fit_kernel, kernels, standardized
from .edf import FS, read_edf
from .extended import summarize
from .features import extract
from .followup import models
from .study import SEED, auc, ci, folds

EPS = 1e-12
# Unit contrasts in the original order O1 T3 Fp1 Fp2 T4 O2. Sign is immaterial.
CONTRASTS = np.array(
    [
        [1, 0, 0, 0, 0, -1],
        [0, 1, 0, 0, -1, 0],
        [0, 0, 1, -1, 0, 0],
        [1, 0, -1, -1, 0, 1],
        [1, -1, 0, 0, -1, 1],
        [0, 1, -1, -1, 1, 0],
    ],
    float,
)
CONTRASTS /= np.linalg.norm(CONTRASTS, axis=1, keepdims=True)


def spatial(x, valid):
    """Dominant spatial contrast, dwell and transitions. Never join separate seconds."""
    ok = valid.all(0)
    if ok.sum() < 3:
        return np.full(48, np.nan)
    epoch = x[:, ok].transpose(1, 0, 2)
    f = np.fft.rfft(epoch, axis=-1)
    f[:, :, :3] = 0
    f[:, :, 31:] = 0
    signal = np.fft.irfft(f, n=FS, axis=-1)
    proj = abs(CONTRASTS @ signal)
    state = proj.argmax(axis=1)
    occ = np.bincount(state.ravel(), minlength=6)
    mat = (
        np.bincount((state[:, :-1] * 6 + state[:, 1:]).ravel(), minlength=36).reshape(
            6, 6
        )
        + 0.5
    )
    strength = np.median(proj, axis=(0, 2))
    return np.r_[
        occ / occ.sum(),
        strength / (strength.sum() + EPS),
        (mat / mat.sum(1, keepdims=True)).ravel(),
    ]


def pattern_entropy(x, lag):
    """Ordinal patterns of three samples at a fixed lag; average entropy per channel."""
    a, b, c = x[:, :, : -2 * lag], x[:, :, lag:-lag], x[:, :, 2 * lag :]
    # Lehmer code, with ties broken by position.
    code = 2 * ((a > b).astype(int) + (a > c)) + (b > c)
    prob = np.stack([(code == j).mean(-1) for j in range(6)])
    return -(prob * np.log(prob + EPS)).sum(0) / np.log(6)


def fixed_window(x, valid):
    """Compute temporal, background slope, alpha peak and coarse spatial dynamics."""
    x = x - x.mean(-1, keepdims=True)
    spec = np.abs(np.fft.rfft(x * np.hanning(FS), axis=-1)) ** 2
    logp = np.log(spec + EPS)
    freq = np.r_[3:7, 15:36]
    l = np.log(freq)
    slope = logp[:, :, freq] @ (l - l.mean()) / np.sum((l - l.mean()) ** 2)
    intercept = logp[:, :, freq].mean(2) - slope * l.mean()
    excess = logp[:, :, 7:14] - (
        intercept[:, :, None] + slope[:, :, None] * np.log(np.arange(7, 14))
    )
    desc = np.stack(
        [slope, excess.max(2), excess.argmax(2) + 7, excess.mean(2)], axis=2
    )
    d = np.diff(x, axis=2)
    sd = x.std(2) + EPS
    mobility = (d.std(2) + EPS) / sd
    complexity = (np.diff(d, axis=2).std(2) + EPS) / (d.std(2) + EPS) / mobility
    temporal = np.stack(
        [
            mobility,
            complexity,
            np.median(abs(d), axis=2) / sd,
            (np.diff(np.signbit(x), axis=2)).mean(2),
            *(pattern_entropy(x, lag) for lag in (1, 3, 7, 12)),
        ],
        axis=2,
    )
    # A separate representation for low-frequency frontal activity: may include eye movements.
    eye = np.stack(
        [np.log(spec[:, :, 1:4].sum(-1) + EPS), np.log(np.ptp(x, axis=2) + EPS)], axis=2
    )
    out = {}
    for name, val in [("slope", desc), ("temporal", temporal), ("slow", eye)]:
        val[~valid] = np.nan
        med = summarize(val, axis=1)
        out[name] = np.r_[
            med.ravel(), summarize(abs(val - med[:, None]), axis=1).ravel()
        ]
    out["spatial"] = spatial(x, valid)
    return out


def features(rec):
    # All selected tasks are at least 22 s. No duration, timestamps or metadata enter.
    if rec.samples.shape[1] < 20:
        raise ValueError("Ожидается не менее 20 секунд на таблицу.")
    a, b = [], []
    for sl in [slice(0, 20), slice(-20, None)]:
        crop = replace(rec, samples=rec.samples[:, sl], clipped=rec.clipped[:, sl])
        ok = np.asarray(extract(crop, True)["valid"])
        a.append(fixed_window(crop.samples, ok))
        b.append(ok.mean())
    out = {k: np.stack([a[0][k], a[1][k]]) for k in a[0]}
    out["window_qc"] = np.array(b)[:, None]
    return out


def collect_edges(root, pairs):
    result = []
    for person, pair in pairs.items():
        visits = []
        for tasks in pair["tasks"]:
            rows = []
            for row in tasks:
                rec = read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
                if rec.digest != row["digest"]:
                    raise ValueError("Запись изменилась после формирования выборки.")
                rows.append(features(rec))
            v = {}
            for name in rows[0]:
                x = np.stack([r[name] for r in rows])
                v[name] = summarize(x.mean(1))
                v["end_minus_start_" + name] = summarize(x[:, 1] - x[:, 0])
                v["first_" + name] = summarize(x[:, 0])
            visits.append(v)
        result.append(visits)
    return {
        k: np.array([[v[k] for v in group] for group in result]) for k in result[0][0]
    }


SIGNAL = ("slope", "temporal", "spatial")
CHANGES = tuple("end_minus_start_" + k for k in SIGNAL)
PRIMARY = SIGNAL + CHANGES
OTHER = (
    "slow",
    "end_minus_start_slow",
    "window_qc",
    "first_slope",
    "first_temporal",
    "first_spatial",
)
TIMING = ("behavior", "pauses")


def fit_visits(blocks, tr, te, trees=True):
    """Fixed pipelines only. Treat visits separately at inference."""
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    old = models(blocks, tr, te, False)
    result = {k: old[k] for k in ("original", "protocol", "protocol_shape")}
    raw = {}
    for name in PRIMARY + OTHER:
        a, b = standardized(blocks[name], tr, te)
        raw[name] = (a, b)
        _, k, h = next(kernels(a, b))
        result[name] = fit_kernel(k, h, 5)
    result["eeg_edges"] = np.mean([result[k] for k in PRIMARY], axis=0)
    result["eeg_fixed"] = np.mean([result["first_" + k] for k in SIGNAL], axis=0)
    result["timing_eeg"] = result["protocol"] * 0.67 + result["eeg_edges"] * 0.33
    if trees:
        banks = ("baseline", "shape", "temporal", "spatial", "slope") + CHANGES
        for name in ("baseline", "shape", *TIMING):
            raw[name] = standardized(blocks[name], tr, te)
        for label, names in [("trees_eeg", banks), ("trees_timing", TIMING)]:
            x, y = [np.hstack([raw[k][j] for k in names]) for j in (0, 1)]
            model = ExtraTreesClassifier(
                n_estimators=160,
                max_features="sqrt",
                min_samples_leaf=6,
                random_state=SEED,
                n_jobs=1,
            )
            model.fit(x, np.tile([0, 1], len(tr)))
            result[label] = (model.predict_proba(y)[:, 1] - 0.5).reshape(-1, 2)
    return result


def visit_predictions(blocks, indices, seed=SEED, trees=True):
    out = {}
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(indices):
        pred = fit_visits(blocks, indices[tr], indices[te], trees)
        for k, p in pred.items():
            out.setdefault(k, np.zeros((len(indices), 2)))[te] = p
    return out


def evaluate_visits(blocks, pairs, repeats=10):
    complete = np.array([all(len(t) == 5 for t in p["tasks"]) for p in pairs.values()])
    strict = np.array([p["strict"] for p in pairs.values()])
    years = np.array(
        [[int(t[0]["date"][:4]) for t in p["tasks"]] for p in pairs.values()]
    )
    ix = np.arange(len(pairs))
    cohorts = {"main": ix, "strict": ix[strict], "complete": ix[complete]}

    def comparator(name):
        return (
            "protocol"
            if name in ("timing_eeg", "protocol_shape", "trees_timing")
            else "original"
        )

    summary = {}
    for cohort, index in cohorts.items():
        scores = visit_predictions(blocks, index)
        summary[cohort] = {
            k: compare(v, scores[comparator(k)], False) for k, v in scores.items()
        }
    y = years.max()
    tr, te = ix[years.max(1) < y], ix[years.min(1) == y]
    scores = fit_visits(blocks, tr, te)
    summary["year"] = {"last": int(y), "train": len(tr), "test": len(te)}
    summary["latest"] = {
        k: compare(v, scores[comparator(k)], False) for k, v in scores.items()
    }
    runs = [visit_predictions(blocks, ix, seed=i) for i in range(repeats)]
    for name, row in summary["main"].items():
        acc = np.array([((r[name] >= 0) == [False, True]).mean() for r in runs])
        row["accuracy_range"] = np.percentile(acc, [0, 50, 100]).tolist()
        row["auc_range"] = np.percentile(
            [auc(r[name]) for r in runs], [0, 50, 100]
        ).tolist()
        refacc = np.array(
            [((r[comparator(name)] >= 0) == [False, True]).mean() for r in runs]
        )
        row["wins"] = int((acc > refacc).sum())
    return summary


def disjoint_features(rec):
    """Two 10 s windows at opposite ends and a fixed 0..10 vs 10..20 early control."""
    if rec.samples.shape[1] < 20:
        raise ValueError("Необходимо 20 с.")
    measurements = []
    for sl in [slice(0, 10), slice(10, 20), slice(-10, None)]:
        crop = replace(rec, samples=rec.samples[:, sl], clipped=rec.clipped[:, sl])
        ok = np.asarray(extract(crop, True)["valid"])
        vals = fixed_window(crop.samples, ok)
        # One-second Fourier projection suppresses very slow drift and high-frequency activity.
        xf = np.fft.rfft(crop.samples, axis=-1)
        xf[:, :, :4] = 0
        xf[:, :, 31:] = 0
        vals["filtered"] = fixed_window(np.fft.irfft(xf, n=FS, axis=-1), ok)["temporal"]
        vals["qc"] = ok.mean(1)
        measurements.append(vals)
    start, second, last = measurements
    return {
        "disjoint": last["temporal"] - start["temporal"],
        "early_control": second["temporal"] - start["temporal"],
        "bandpass": last["filtered"] - start["filtered"],
        "disjoint_qc": last["qc"] - start["qc"],
    }


def collect_disjoint(root, pairs):
    groups = []
    for person, pair in pairs.items():
        visits = []
        for tasks in pair["tasks"]:
            rows = []
            for row in tasks:
                rec = read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
                if rec.digest != row["digest"]:
                    raise ValueError("Изменились входные файлы.")
                rows.append(disjoint_features(rec))
            visits.append(
                {k: summarize(np.stack([v[k] for v in rows])) for k in rows[0]}
            )
        groups.append(visits)
    return {
        k: np.array([[v[k] for v in group] for group in groups]) for k in groups[0][0]
    }


def clinical_inputs(blocks, pairs, matched):
    ix = [
        i
        for i, k in enumerate(pairs)
        if k in matched
        and all(isinstance(z, (int, float)) and np.isfinite(z) for z in matched[k][1:])
    ]
    y = np.array([matched[list(pairs)[i]][1:] for i in ix], float)
    columns = [
        "baseline",
        "temporal",
        "end_minus_start_temporal",
        "slope",
        "spatial",
        "disjoint",
    ]
    return {k: blocks[k][ix] for k in columns}, y


def clinical_design(x, before, tr, te):
    # All normalizers operate on training people only. Scores are predicted for visit two.
    kc = []
    for name in x:
        a, b = standardized(x[name], tr, te)
        a, b = a[1::2] - a[::2], b[1::2] - b[::2]
        v = a.mean(0)
        kc.append(((a - v) / np.sqrt(a.shape[1]), (b - v) / np.sqrt(b.shape[1])))

    def merge(cases):
        return tuple(
            np.hstack([c[i] for c in cases]) / np.sqrt(len(cases)) for i in (0, 1)
        )

    eeg = merge(kc)
    z = (before - before[tr].mean()) / max(before[tr].std(), 1.0)
    prior = z[tr, None], z[te, None]
    return {
        "spectrum": kc[0],
        "eeg": eeg,
        "prior": prior,
        "prior_eeg": merge([prior, eeg]),
    }


def clinical(x, y):
    pre, post = y.T
    growth = post > pre
    n = len(y)
    if growth.sum() < 5 or (~growth).sum() < 5:
        raise ValueError("Меньше пяти событий в одном из классов.")

    def predict_change(tr, te):
        predictions = {
            "median": pre[te] - np.median(pre[tr] - post[tr]),
            "unchanged": pre[te],
        }
        for k, (a, b) in clinical_design(x, pre, tr, te).items():
            # Forecast follow-up CAPS from prior; for signal-only models predict the difference.
            u = (post - pre)[tr] if k in ("spectrum", "eeg") else post[tr]
            alpha = np.linalg.solve(a @ a.T + 5 * np.eye(len(a)), u - u.mean())
            predictions[k] = u.mean() + b @ a.T @ alpha
            if k in ("spectrum", "eeg"):
                predictions[k] += pre[te]
        return predictions

    pred = {}
    for tr, te in folds(n):
        for k, z in predict_change(tr, te).items():
            pred.setdefault(k, np.zeros(n))[te] = z
    ix = np.random.default_rng(SEED).integers(0, n, (4000, n))
    result = {"n": n, "growth": int(growth.sum()), "mae": {}, "alarm": {}}
    for k, z in pred.items():
        ref = "prior" if k == "prior_eeg" else "median"
        err = np.abs(z - post)
        delta = err - np.abs(pred[ref] - post)
        result["mae"][k] = {
            "mae": float(err.mean()),
            "delta_ref": ref,
            "delta": float(delta.mean()),
            "delta_ci": ci(delta[ix].mean(1)),
            "predicted_growth": int((z > pre).sum()),
            "detected": int(((z > pre) & growth).sum()),
        }
    # Independent rare-event question. Balanced least squares with a fixed zero cutoff.
    for seed in [SEED, *range(20)]:
        predictions = {}
        for tr, te in StratifiedKFold(
            n_splits=5, shuffle=True, random_state=seed
        ).split(pre, growth):
            tag = growth[tr].astype(float)
            w = np.where(tag == 1, 0.5 / tag.mean(), 0.5 / (1 - tag.mean()))
            for k, (a, b) in clinical_design(x, pre, tr, te).items():
                center = np.average(a, weights=w, axis=0)
                a = a - center
                alpha = np.linalg.solve(a @ a.T + 5 * np.diag(1 / w), 2 * tag - 1)
                predictions.setdefault(k, np.zeros(n))[te] = (b - center) @ a.T @ alpha
        for k, z in predictions.items():
            pos = z >= 0
            tp = int((pos & growth).sum())
            fp = int((pos & ~growth).sum())
            result["alarm"].setdefault(k, []).append(
                {
                    "tp": tp,
                    "fp": fp,
                    "fn": int(growth.sum() - tp),
                    "tn": int((~growth).sum() - fp),
                    "ppv": tp / max(1, tp + fp),
                    "auc": float(roc_auc_score(growth, z)),
                    "ap": float(average_precision_score(growth, z)),
                }
            )
    return result


def temporal_fold(blocks, tr, te):
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    old = models(blocks, tr, te, False)
    scores = {k: old[k] for k in ("original", "protocol")}
    for k in (
        "end_minus_start_temporal",
        "disjoint",
        "bandpass",
        "early_control",
        "disjoint_qc",
    ):
        a, b = standardized(blocks[k], tr, te)
        _, g, h = next(kernels(a, b))
        scores[k] = fit_kernel(g, h, 5)
    scores["timing_disjoint"] = (2 * old["protocol"] + scores["disjoint"]) / 3
    scores["timing_temporal"] = (
        2 * old["protocol"] + scores["end_minus_start_temporal"]
    ) / 3
    return scores


def stress_test(blocks, pairs):
    years = np.array(
        [[int(t[0]["date"][:4]) for t in p["tasks"]] for p in pairs.values()]
    )
    long = np.array(
        [
            all(all(r["seconds"] >= 40 for r in t) for t in p["tasks"])
            for p in pairs.values()
        ]
    )
    strict = np.array([p["strict"] for p in pairs.values()])
    complete = np.array([all(len(t) == 5 for t in p["tasks"]) for p in pairs.values()])
    ids = np.arange(len(pairs))

    def cv(idx, seed):
        preds = {}
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(idx):
            for k, v in temporal_fold(blocks, idx[tr], idx[te]).items():
                preds.setdefault(k, np.zeros((len(idx), 2)))[te] = v
        return preds

    def report(s):
        return {
            k: compare(
                v, s["protocol" if k.startswith("timing_") else "original"], False
            )
            for k, v in s.items()
        }

    out = {
        name: report(cv(idx, SEED))
        for name, idx in [
            ("main", ids),
            ("long", ids[long]),
            ("strict", ids[strict]),
            ("complete", ids[complete]),
        ]
    }
    y = years.max()
    out["latest"] = report(
        temporal_fold(blocks, ids[years.max(1) < y], ids[years.min(1) == y])
    )
    runs = [cv(ids, seed=i) for i in range(20)]
    for k, row in out["main"].items():
        acc = np.array([((r[k] >= 0) == [False, True]).mean() for r in runs])
        row["accuracy_range"] = np.percentile(acc, [0, 50, 100]).tolist()
        row["auc_range"] = np.percentile(
            [auc(r[k]) for r in runs], [0, 50, 100]
        ).tolist()
        refname = "protocol" if k.startswith("timing_") else "original"
        refacc = np.array([((r[refname] >= 0) == [False, True]).mean() for r in runs])
        row["win_tie_loss"] = [
            int((acc > refacc).sum()),
            int((acc == refacc).sum()),
            int((acc < refacc).sum()),
        ]
    return out


def permutation_family(blocks, reps=1999):
    """Refit a family of fixed linear kernels after swapping visit labels within subjects.

    This accounts only for this set of representations, not previous exploration.
    """
    names = PRIMARY + OTHER + ("disjoint", "early_control", "bandpass", "disjoint_qc")
    n = len(blocks[names[0]])
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(n, reps + 1))
    signs[:, 0] = 1
    null = []
    for name in names:
        yhat = np.zeros((n, 2, reps + 1))
        for tr, te in folds(n):
            a, b = standardized(blocks[name], tr, te)
            a = a / np.sqrt(a.shape[1])
            b = b / np.sqrt(b.shape[1])
            # Training features are centered. Each two-row label is [-s_i, +s_i].
            w = (
                np.linalg.solve(a.T @ a + 5 * np.eye(a.shape[1]), a[1::2].T - a[::2].T)
                @ signs[tr]
            )
            denom = np.sqrt(
                np.maximum(np.sum(w * ((a.T @ a) @ w), axis=0) / len(a), 1e-16)
            )
            yhat[te] = ((b @ w) / denom).reshape(len(te), 2, reps + 1)
        oriented = np.where(signs[:, None, :] > 0, yhat, yhat[:, ::-1])
        null.append(auc(oriented.transpose(2, 0, 1)))
    matrix = np.stack(null)
    mx = matrix[:, 1:].max(0)
    return {
        k: {
            "auc": float(v[0]),
            "raw_p": float((1 + np.sum(v[1:] >= v[0])) / (1 + reps)),
            "max_p": float((1 + np.sum(mx >= v[0])) / (1 + reps)),
        }
        for k, v in zip(names, matrix)
    }


def selection_audit(blocks):
    """Select one EEG representation only inside the training participants."""
    from collections import Counter

    labels = PRIMARY + (
        "first_slope",
        "first_temporal",
        "first_spatial",
        "slow",
        "end_minus_start_slow",
        "disjoint",
        "bandpass",
        "early_control",
    )

    def sets(tr, te):
        ref = models(blocks, tr, te, False)
        eeg = {"original": ref["original"]}
        for name in labels:
            a, b = standardized(blocks[name], tr, te)
            _, g, h = next(kernels(a, b))
            eeg[name] = fit_kernel(g, h, 5)
        combined = {"protocol": ref["protocol"]}
        for k, v in eeg.items():
            if k != "original":
                combined[k] = (2 * ref["protocol"] + v) / 3
        return eeg, combined

    n = len(blocks["baseline"])
    selected = [np.zeros((n, 2)) for _ in range(2)]
    base = [np.zeros((n, 2)) for _ in range(2)]
    choices = [Counter(), Counter()]
    for fold_no, (tr, te) in enumerate(folds(n)):
        candidates = [{}, {}]
        for ta, tb in KFold(4, shuffle=True, random_state=SEED + fold_no + 1).split(tr):
            for d, sc in enumerate(sets(tr[ta], tr[tb])):
                for k, v in sc.items():
                    candidates[d].setdefault(k, np.zeros((len(tr), 2)))[tb] = v
        for d, sc in enumerate(sets(tr, te)):
            best = max(candidates[d], key=lambda k: float(auc(candidates[d][k])))
            choices[d][best] += 1
            base[d][te] = sc[("original", "protocol")[d]]
            selected[d][te] = sc[best]
    return {
        name: {
            "winners": dict(choices[d]),
            "quality": compare(selected[d], base[d], False),
        }
        for d, name in enumerate(("eeg", "combined"))
    }


def run(root, workbook=None, output=Path(".local")):
    """Rebuild from the primary files. Persist one aggregate JSON only."""
    from .cohort import clean, save, scales, scan
    from .extended import dataset
    from .followup import add_pauses

    pairs, _ = clean(scan(root))
    n = len(pairs)
    if n < 12:
        raise ValueError("Недостаточно участников для проверки.")
    with threadpool_limits(1):
        blocks = dataset(root, pairs)
        add_pauses(blocks, root, pairs)
        blocks.update(collect_edges(root, pairs))
        blocks.update(collect_disjoint(root, pairs))
        result = {
            "n": n,
            "files": sum(len(v) for p in pairs.values() for v in p["tasks"]),
            "shorter_than_40": sum(
                r["seconds"] < 40 for p in pairs.values() for v in p["tasks"] for r in v
            ),
            "visits": evaluate_visits(blocks, pairs),
            "stress": stress_test(blocks, pairs),
            "permutation": permutation_family(blocks),
            "selection": selection_audit(blocks),
        }
        if workbook:
            matched, _ = scales(workbook, pairs)
            result["clinical"] = clinical(*clinical_inputs(blocks, pairs, matched))
    Path(output).mkdir(parents=True, exist_ok=True)
    save(Path(output) / "recheck.json", result)
    return result


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(
        description="Проверка изменения ЭЭГ между началом и концом задания"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".local"))
    args = parser.parse_args()
    res = run(args.root, args.workbook, args.output)
    print(
        f"Проверено участников: {res['n']}. Сводные результаты: {args.output / 'recheck.json'}"
    )
