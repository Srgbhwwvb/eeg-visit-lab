"""Within-task contrasts and spatial covariance, evaluated on unseen participants."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .benchmark import compare, standardized
from .cohort import clean, save, scales, scan
from .edf import FS, read_edf
from .extended import dataset
from .features import extract
from .followup import add_pauses
from .recheck import collect_edges
from .study import SEED, auc, predict, train

BANDS = ((2, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
EYE = np.eye(6)


def spd_op(a, op):
    values, vectors = np.linalg.eigh((a + np.swapaxes(a, -1, -2)) * 0.5)
    vals = op(values)
    return (vectors * vals[..., None, :]) @ np.swapaxes(vectors, -1, -2)


def logm(a):
    return spd_op(a, lambda v: np.log(np.maximum(v, 1e-10)))


def affine_mean(covs, steps=12):
    """Fixed point affine-invariant mean per band, reference fitted on train only."""
    center = spd_op(logm(covs).mean(0), np.exp)
    for _ in range(steps):
        root = spd_op(center, np.sqrt)
        inv = np.linalg.inv(root)
        delta = logm(inv @ covs @ inv).mean(0)
        if np.max(abs(delta)) < 1e-7:
            break
        center = root @ spd_op(delta, np.exp) @ root
    return center


def tangent(covs, reference):
    inv = spd_op(reference, lambda z: 1 / np.sqrt(z))
    z = logm(inv @ covs @ inv)
    i, j = np.triu_indices(6)
    return z[..., i, j] * np.where(i == j, 1, np.sqrt(2))


def covariances(rec):
    """Return one SPD matrix per edge and band. Invalid channels have no cross-terms."""
    if rec.samples.shape[1] < 20:
        raise ValueError("Нужно не менее 20 с.")
    valid = np.array(extract(rec, True)["valid"])

    def edge(sl):
        x = rec.samples[:, sl]
        x = (x - x.mean(-1, keepdims=True)) * np.hanning(FS)
        z = np.fft.rfft(x, axis=-1).transpose(1, 0, 2)
        mask = valid[:, sl].T
        result = []
        for lo, hi in BANDS:
            f = z[:, :, lo:hi] * mask[..., None]
            c = (f @ f.conj().transpose(0, 2, 1)).real
            # Cap isolated seconds of particularly high power.
            power = np.trace(c, axis1=-2, axis2=-1) / np.maximum(mask.sum(1), 1)
            ref = np.median(power[power > 0]) if np.any(power > 0) else 1.0
            c = c / np.maximum(power[:, None, None] / max(ref * 4, 1e-10), 1)
            c += ((~mask) * ref)[:, :, None] * EYE
            c = c.mean(0)
            result.append(0.95 * c + 0.05 * max(np.trace(c) / 6, 1e-9) * EYE)
        return np.stack(result)

    return np.stack([edge(slice(0, 20)), edge(slice(-20, None))])


def spatial_blocks(root, pairs):
    out = []
    for person, pair in pairs.items():
        by_visit = []
        for tasks in pair["tasks"]:
            matrices = []
            for row in tasks:
                rec = read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
                if rec.digest != row["digest"]:
                    raise ValueError("Файл изменился после проверки.")
                matrices.append(covariances(rec))
            by_visit.append(spd_op(logm(np.stack(matrices)).mean(0), np.exp))
        out.append(by_visit)
    return np.asarray(out)


def geometry(covs, tr):
    ref = affine_mean(covs[tr].reshape(-1, len(BANDS), 6, 6))
    v = tangent(covs, ref).reshape(len(covs), 2, 2, -1)
    return {"cov_level": v.mean(2), "cov_delta": v[:, :, 1] - v[:, :, 0]}


SIZES = (1, 2, 3, 5, 8, 16, 96)
EDGE = "end_minus_start_temporal"


def ridge(a, b, reg=5.0):
    """Primal form of the linear kernel in benchmark.fit_kernel."""
    y = np.tile([-1.0, 1], len(a) // 2)
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * reg * a.shape[1], a.T @ y)
    return ((b @ w) / max(np.std(a @ w), 1e-8)).reshape(-1, 2)


def score_rank(a):
    d = a[1::2] - a[::2]
    strength = d.mean(0) * np.sqrt(len(d)) / np.maximum(d.std(0, ddof=1), 0.25)
    return np.argsort(-abs(strength), kind="stable")


def shortlist(blocks, tr, te, drop=None):
    """Rank using pairs in training. Each test row is classified on its own."""
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    ans = {}
    for k in ("behavior", "pauses"):
        ans[k] = ridge(*standardized(blocks[k], tr, te))
    ans["protocol"] = (ans["behavior"] + ans["pauses"]) / 2
    a, b = standardized(blocks[EDGE], tr, te)
    rank = score_rank(a)
    if drop is not None:
        rank = rank[(rank % 48) // 8 != drop]
    for k in SIZES:
        ix = rank[:k]
        val = ridge(a[:, ix], b[:, ix])
        ans["eeg" + str(k)] = val
        ans["combined" + str(k)] = (val + ans["protocol"]) / 2
    ans["old_combo"] = (ans["protocol"] * 2 + ans["eeg96"]) / 3
    return ans, rank[:2]


def inner_winners(blocks, tr, seed):
    """Re-estimate scaling, ranking, coefficients and blending inside each inner fold."""
    predictions = {}
    for u, v in KFold(4, shuffle=True, random_state=seed).split(tr):
        z, _ = shortlist(blocks, tr[u], tr[v])
        for k, r in z.items():
            predictions.setdefault(k, np.zeros((len(tr), 2)))[v] = r
    eeg = ["eeg" + str(k) for k in SIZES]
    combined = ["protocol", "old_combo"] + ["combined" + str(k) for k in SIZES]
    return {
        space: max(family, key=lambda k: float(auc(predictions[k])))
        for space, family in [("eeg", eeg), ("combined", combined)]
    }


def study_fold(blocks, tr, te, seed, responders=None, with_cov=False, nested=True):
    ans, rank = shortlist(blocks, tr, te)
    choice = {}
    if nested:
        choice = inner_winners(blocks, tr, seed)
        for key, winner in choice.items():
            ans["nested_" + key] = ans[winner]
    ans["original"] = predict(train(blocks["baseline"][tr]), blocks["baseline"][te])
    excluded, _ = shortlist(blocks, tr, te, drop=5)
    ans.update(no_o2=excluded["eeg2"], combined_no_o2=excluded["combined2"])
    if with_cov:
        for key, x in geometry(blocks["spd"], tr).items():
            ans[key] = ridge(*standardized(x, tr, te))
        ans["cov_both"] = (ans["cov_level"] + ans["cov_delta"]) / 2
    if responders is not None:
        eligible = tr[np.isfinite(responders[tr])]
        if len(eligible) < 10:
            raise ValueError("Слишком мало пар с оценкой CAPS.")
        cut = np.median(responders[eligible])
        good = eligible[responders[eligible] >= cut]
        for k, key in [
            (EDGE, "respond_delta"),
            ("temporal", "respond_level"),
            ("baseline", "respond_base"),
        ]:
            ans[key] = ridge(*standardized(blocks[k], good, te))
        ans["respond_top2"] = shortlist(blocks, good, te)[0]["eeg2"]
    return ans, rank, choice


def cross_validate(blocks, index, seed=SEED, leave_one=False, **options):
    out = {}
    chosen = Counter()
    freq = Counter()
    splits = KFold(len(index) if leave_one else 5, shuffle=True, random_state=seed)
    for i, (a, b) in enumerate(splits.split(index)):
        ans, rank, choice = study_fold(
            blocks, index[a], index[b], seed + i + 1, **options
        )
        chosen.update(choice.values())
        freq.update(map(int, rank))
        for k, v in ans.items():
            out.setdefault(k, np.full((len(index), 2), np.nan))[b] = v
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Неполные прогнозы.")
    return out, dict(chosen), {str(k): v for k, v in freq.items()}


def reference(k):
    if k.startswith("combined") or k in ("old_combo", "nested_combined", "protocol"):
        return "protocol"
    return "original"


def summarize_scores(scores, keys=None):
    keys = keys or list(scores)
    rows = {k: compare(scores[k], scores[reference(k)], False) for k in keys}
    for k in ("combined2", "nested_combined"):
        if k not in keys:
            continue
        vs = compare(scores[k], scores["old_combo"], False)
        rows[k]["vs_previous"] = {
            t: vs[t]
            for t in ("delta", "delta_ci", "delta_accuracy", "delta_accuracy_ci")
        }
    return rows


def assess(blocks, pairs, responses=None, repeats=20):
    n = len(pairs)
    index = np.arange(n)
    out = {}
    focus = [
        "original",
        "protocol",
        "old_combo",
        "eeg96",
        "eeg2",
        "combined2",
        "nested_eeg",
        "nested_combined",
        "no_o2",
        "combined_no_o2",
    ]
    main, chosen, freq = cross_validate(
        blocks, index, responders=responses, with_cov=True
    )
    out["main"] = summarize_scores(main)
    out["main_selection"] = chosen
    out["main_feature_frequency"] = freq
    loo, wins, hits = cross_validate(blocks, index, leave_one=True)
    out["loo"] = summarize_scores(loo, focus)
    out["loo_selection"] = wins
    out["loo_feature_frequency"] = hits
    splits = [cross_validate(blocks, index, seed=i)[0] for i in range(repeats)]
    out["repeats"] = {}
    for key in focus:

        def acc(r, k):
            return float(np.mean((r[k] >= 0) == [False, True]))

        ar = [acc(r, key) for r in splits]
        au = [float(auc(r[key])) for r in splits]
        out["repeats"][key] = {
            "runs": repeats,
            "accuracy_min_median_max": np.percentile(ar, [0, 50, 100]).tolist(),
            "auc_min_median_max": np.percentile(au, [0, 50, 100]).tolist(),
            "beats_reference": sum(
                acc(r, key) > acc(r, reference(key)) for r in splits
            ),
            "beats_previous": sum(acc(r, key) > acc(r, "old_combo") for r in splits),
        }
    latest = np.array(
        [[int(t[0]["date"][:4]) for t in p["tasks"]] for p in pairs.values()]
    )
    year = latest.max()
    tr = index[latest.max(1) < year]
    te = index[latest.min(1) == year]
    if len(tr) >= 10 and len(te) >= 2:
        score, rank, sel = study_fold(blocks, tr, te, SEED + 1)
        out["latest"] = {
            "year": int(year),
            "train": len(tr),
            "test": len(te),
            "selected": sel,
            "features": rank.tolist(),
            "quality": summarize_scores(score, focus),
        }
    for cohort, mask in [
        (
            "long",
            [
                all(r["seconds"] >= 40 for t in p["tasks"] for r in t)
                for p in pairs.values()
            ],
        ),
        ("complete", [all(len(t) == 5 for t in p["tasks"]) for p in pairs.values()]),
        ("strict", [p["strict"] for p in pairs.values()]),
    ]:
        if sum(mask) >= 10:
            subset = cross_validate(blocks, index[mask])[0]
            out[cohort] = summarize_scores(subset, focus)
    return out


def perturbations(rec):
    """Stress tests with fixed choices around the original 20-second windows."""
    from dataclasses import replace

    from scipy.signal import butter, sosfiltfilt

    from .recheck import fixed_window

    def edges(r, width, offset=0):
        pair = []
        for sl in (
            slice(offset, offset + width),
            slice(-width - offset, -offset or None),
        ):
            crop = replace(r, samples=r.samples[:, sl], clipped=r.clipped[:, sl])
            mask = np.asarray(extract(crop, True)["valid"])
            pair.append(fixed_window(crop.samples, mask)["temporal"])
        return pair[1] - pair[0]

    filt = sosfiltfilt(
        butter(3, (2, 38), fs=FS, btype="bandpass", output="sos"),
        rec.samples.reshape(6, -1),
    )
    return {
        "trim_one": edges(rec, 20, 1),
        "w18": edges(rec, 18),
        "w22": edges(rec, 22),
        "filtered": edges(replace(rec, samples=filt.reshape(rec.samples.shape)), 20),
    }


def robustness_inputs(root, pairs):
    from .extended import summarize

    all_visits = []
    for person, pair in pairs.items():
        for tasks in pair["tasks"]:
            rows = []
            for row in tasks:
                rec = read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
                if rec.digest != row["digest"]:
                    raise ValueError("Исходный файл изменился.")
                if rec.samples.shape[1] < 22:
                    raise ValueError("Проверка окон требует не менее 22 секунд.")
                rows.append(perturbations(rec))
            all_visits.append(
                {k: summarize(np.stack([z[k] for z in rows])) for k in rows[0]}
            )
    return {
        k: np.stack([v[k] for v in all_visits]).reshape(len(pairs), 2, -1)
        for k in all_visits[0]
    }


def robustness(blocks, extra):
    """Shift the windows at training and test time; retrain and reselect both features."""
    out = {}
    # Avoid dependence on one cut point. Controls are kept separate.
    around = np.stack([extra["w18"], blocks[EDGE], extra["w22"]])
    extra = {
        **extra,
        "average": np.mean(around, axis=0),
        "median": np.median(around, axis=0),
    }
    for k, tensor in extra.items():
        local = {**blocks, EDGE: tensor}
        scores, _, frequency = cross_validate(
            local, np.arange(len(tensor)), nested=False
        )
        out[k] = {
            "quality": summarize_scores(scores, ["eeg2", "combined2"]),
            "frequency": frequency,
        }
    return out


def paired_null(x, reps=1999):
    """Shuffle within people. Repeat rank selection and ridge fitting for every shuffle.

    The maximum corrects only the seven feature counts in this analysis.
    The input is EEG only. Test outcomes never contribute to the ranking.
    """
    if x.shape[1:] != (2, 96):
        raise ValueError("Нужны два визита с 96 характеристиками.")
    n = len(x)
    rng = np.random.default_rng(SEED)
    signs = rng.choice([-1.0, 1.0], size=(reps + 1, n))
    signs[0] = 1.0
    scores = np.empty((len(SIZES), reps + 1, n, 2))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(x):
        a, b = standardized(x, tr, te)
        gram = a.T @ a
        d = a[1::2] - a[::2]
        rhs = signs[:, tr] @ d
        variance = ((d**2).sum(0) - rhs**2 / len(tr)) / (len(tr) - 1)
        strength = rhs / np.sqrt(np.maximum(variance, 0.25**2))
        ranks = np.argsort(-abs(strength), axis=1, kind="stable")
        for j, k in enumerate(SIZES):
            if k == 96:
                weights = np.linalg.solve(gram + 5 * k * np.eye(k), rhs.T).T
            else:
                ix = ranks[:, :k]
                matrix = gram[ix[:, :, None], ix[:, None, :]] + 5 * k * np.eye(k)
                coeff = np.linalg.solve(
                    matrix, np.take_along_axis(rhs, ix, axis=1)[..., None]
                )[..., 0]
                weights = np.zeros_like(rhs)
                np.put_along_axis(weights, ix, coeff, axis=1)
            scale = np.maximum((weights @ a.T).std(1), 1e-8)
            val = (weights @ b.T / scale[:, None]).reshape(reps + 1, len(te), 2)
            scores[j][:, te] = np.where(signs[:, te, None] > 0, val, val[:, :, ::-1])
    measure = auc(scores)
    mx = measure[:, 1:].max(0)
    return {
        f"eeg{k}": {
            "auc": float(t[0]),
            "reps": reps,
            "raw_p": float((1 + (t[1:] >= t[0]).sum()) / (1 + reps)),
            "max_p": float((1 + (mx >= t[0]).sum()) / (1 + reps)),
        }
        for k, t in zip(SIZES, measure)
    }


def changes(workbook, pairs):
    matched, _ = scales(workbook, pairs)

    def value(k):
        _, a, b = matched.get(k, (None, None, None))
        return (
            float(a - b)
            if isinstance(a, (int, float)) and isinstance(b, (int, float))
            else np.nan
        )

    return np.array([value(k) for k in pairs])


def run(root, workbook=None, output=Path(".local")):
    with threadpool_limits(1):
        pairs, _ = clean(scan(root))
        if len(pairs) < 12:
            raise ValueError("Недостаточно пар.")
        blocks = dataset(root, pairs)
        add_pauses(blocks, root, pairs)
        blocks.update(collect_edges(root, pairs))
        blocks["spd"] = spatial_blocks(root, pairs)
        response = changes(workbook, pairs) if workbook else None
        result = assess(blocks, pairs, response)
        result["permutation"] = paired_null(blocks[EDGE])
        result["robustness"] = robustness(blocks, robustness_inputs(root, pairs))
        Path(output).mkdir(parents=True, exist_ok=True)
        save(Path(output) / "refine.json", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение моделей с отбором признаков ЭЭГ по участникам"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".local"))
    args = parser.parse_args()
    run(args.root, args.workbook, args.output)
