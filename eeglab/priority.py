"""Research comparisons for single-visit prediction. Only aggregates leave this module."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .benchmark import compare, standardized
from .cohort import clean, save, scan
from .edf import CHANNELS, FS, read_edf
from .extended import summarize
from .features import extract
from .followup import clock_seconds, pause_features
from .recheck import fixed_window
from .refine import changes, ridge, score_rank
from .repeated import add_views, durations, family, prepare, scaled_values, view_penalty
from .study import SEED, auc

BANDS = (
    (2, 4),
    (4, 8),
    (8, 13),
    (13, 20),
    (20, 30),
    (30, 40),
    (40, 49),
    (49, 52),
    (52, 60),
)
CHANNEL = np.arange(96) % 48 // 8
LABEL = np.array([False, True])


def edge(rec, sl):
    """Use exactly the original QC windows for all variants, including filters."""
    from dataclasses import replace

    epoch = replace(rec, samples=rec.samples[:, sl], clipped=rec.clipped[:, sl])
    valid = np.array(extract(epoch, True)["valid"])
    signal = epoch.samples
    z = signal - signal.mean(axis=2, keepdims=True)
    spec = abs(np.fft.rfft(z * np.hanning(FS), axis=2)) ** 2
    band = np.stack(
        [np.log(spec[:, :, i:j].mean(-1) + 1e-12) for i, j in BANDS], axis=-1
    )
    band[~valid] = np.nan
    # Filter each second separately so rejected intervals cannot bleed into good ones.
    from scipy.signal import butter, sosfiltfilt

    def filtered(lo, hi):
        filt = butter(4, (lo, hi), fs=FS, btype="bandpass", output="sos")
        return fixed_window(sosfiltfilt(filt, signal, axis=2), valid)["temporal"]

    return {
        "raw": fixed_window(signal, valid)["temporal"],
        "low": filtered(2, 20),
        "high": filtered(20, 40),
        "wide": filtered(2, 40),
        "bands": summarize(band, axis=1),
        "quality": valid.mean(1),
    }


def collect(root, pairs):
    """No ID, file name, time of day or date is a model input."""
    n = len(pairs)
    x = {
        k: np.full((n, 2, 5, 2, *s), np.nan)
        for k, s in {
            "raw": (96,),
            "low": (96,),
            "high": (96,),
            "wide": (96,),
            "bands": (6, len(BANDS)),
            "quality": (6,),
        }.items()
    }
    x["present"] = np.zeros((n, 2, 5), bool)
    x["timing"] = np.full((n, 2, 5, 2), np.nan)
    for i, person in enumerate(pairs.values()):
        for j, tasks in enumerate(person["tasks"]):
            for r in tasks:
                k = int(r["task"]) - 1
                raw = (Path(root) / r["person"] / r["visit"] / r["name"]).read_bytes()
                rec = read_edf(raw)
                if rec.digest != r["digest"] or rec.samples.shape[1] < 20:
                    raise ValueError("Запись изменилась или короче 20 секунд")
                x["present"][i, j, k] = True
                x["timing"][i, j, k] = [clock_seconds(raw), r["seconds"]]
                for h, sl in enumerate((slice(0, 20), slice(-20, None))):
                    for key, v in edge(rec, sl).items():
                        x[key][i, j, k, h] = v
    return x


def protocol(data):
    times = data["timing"]
    out = {}
    for n in (3, 5):
        d = np.full((*times.shape[:2], 7), np.nan)
        g = np.full((*times.shape[:2], 3), np.nan)
        for i, j in np.ndindex(times.shape[:2]):
            t = [
                (k + 1, a, b)
                for k, (a, b) in enumerate(times[i, j, :n])
                if np.isfinite(b)
            ]
            if len(t) < 2:
                continue
            d[i, j] = durations([{"task": k, "seconds": b} for k, _, b in t])
            g[i, j] = pause_features(t)
        out[n] = (d, g)
    return out


def design(data, n=5):
    raw = data["raw"].copy()
    raw[:, :, n:] = np.nan
    present = data["present"].copy()
    present[:, :, n:] = False
    d, g = protocol(data)[n]
    return add_views(
        prepare(
            {
                "delta": raw[:, :, :, 1] - raw[:, :, :, 0],
                "level": raw.mean(3),
                "rest_level": np.full_like(raw[:, :, 0, 0], np.nan),
                "rest_delta": np.full_like(raw[:, :, 0, 0], np.nan),
                "behavior": d,
                "pauses": g,
                "present": present,
            }
        )
    )


def caps_weights(drop):
    """The rank is local to the training set. Missing differences have neutral weight."""
    w = np.ones(len(drop))
    ok = np.isfinite(drop)
    if ok.sum() > 1:
        w[ok] = 0.5 + (rankdata(drop[ok]) - 1) / (ok.sum() - 1)
    return w


def loss(w, gram, linear, difference, mass):
    """Pointwise ridge + within-visit consistency + squared pairwise hinge."""
    gap = np.maximum(1 - difference @ w, 0)
    return (
        w @ gram @ w - 2 * linear @ w + np.dot(mass, gap**2),
        2 * (gram @ w - linear - difference.T @ (mass * gap)),
    )


def fit_block(a, b, penalty, weights, paired=False):
    """Visits are paired only during fitting. Each prediction needs one visit."""
    mass = np.repeat(weights, 2)
    if a.shape[0] != len(mass) or b.shape[0] % 2:
        raise ValueError("Ожидаются пары визитов")
    gram = (a.T * mass) @ a + np.eye(a.shape[1]) * 5 * a.shape[1]
    if penalty is not None:
        z = penalty.reshape(len(weights), -1, a.shape[1]) * np.sqrt(
            weights[:, None, None]
        )
        z = z.reshape(-1, a.shape[1])
        gram += z.T @ z
    linear = a.T @ (mass * np.tile([-1.0, 1], len(weights)))
    w = np.linalg.solve(gram, linear)
    if paired:
        res = minimize(
            loss,
            w,
            args=(gram, linear, a[1::2] - a[::2], weights),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-11, "maxiter": 150},
        )
        if not res.success:
            raise RuntimeError(res.message)
        w = res.x
    return ((b @ w) / max(np.std(a @ w), 1e-8)).reshape(-1, 2)


def views(edge_values):
    return (edge_values[:, :, :, 1] - edge_values[:, :, :, 0], edge_values.mean(3))


def inputs(data):
    x = design(data)
    other = design(data, 3)
    raw = data["raw"]
    band = data["bands"]
    q = data["quality"].mean(3)
    # O2 minus O1 is computed for each task/window before aggregation.
    asym = raw[..., CHANNEL == 5] - raw[..., CHANNEL == 0]
    sp = band[..., 5, :]
    paired = sp - band[..., 0, :]
    stats = {
        "asymmetry": asym,
        "filtered_o2": data["low"][..., CHANNEL == 5],
        "filtered_all": data["low"],
        "power_o2": sp[..., :6],
        "power_asymmetry": paired[..., :6],
        "low_power": sp[..., :4],
        "high_power": sp[..., 4:6],
        "noise_power": sp[..., 6:],
    }
    blocks = {
        k: tuple(summarize(z, axis=2) for z in views(val)) for k, val in stats.items()
    }
    blocks["qc"] = (
        summarize(q, axis=2),
        summarize(abs(q - summarize(q, axis=2)[:, :, None]), axis=2),
    )
    clean = np.nansum(q, axis=2) / x["present"].sum(2)[..., None]
    # Matched filter control. Same O2-only predictor, training labels and QC.
    x["filter_controls"] = {}
    for name in ("low", "high", "wide"):
        a, b = views(data[name][..., CHANNEL == 5])
        x["filter_controls"][name] = {
            "delta": a,
            "level": b,
            "visit": summarize(a, axis=2),
            "mean_level": summarize(b, axis=2),
            "present": x["present"],
        }
    return x, other, blocks, clean


def std_block(x, which, tr, te):
    name = "visit" if which == "delta" else "mean_level"
    a, params = standardized(x[name], tr, te, parameters=True)
    b = scaled_values(x[name][te], params).reshape(2 * len(te), -1)
    z = scaled_values(x[which][tr], params)
    pen = view_penalty(z, x["present"][tr], a.reshape(len(tr), 2, -1))
    return a, b, pen, score_rank(a)


def predict_pool(x, tr, te):
    v, t = family(x, tr, te)
    return (v["pool"][:, :, 0] + t) / 2


def candidate(data, tr, te, d, full=True):
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников")
    x, _, blocks, quality = data
    dlt = std_block(x, "delta", tr, te)
    lvl = std_block(x, "level", tr, te)
    timing = [standardized(x[k], tr, te) for k in ("behavior", "pauses")]
    ones = np.ones(len(tr))
    weights = caps_weights(d[tr])

    def component(part, k, keep=None, mass=ones, paired=False):
        a, b, pen, rank = part
        ix = (rank if keep is None else rank[keep[rank]])[:k]
        return fit_block(a[:, ix], b[:, ix], pen[:, ix], mass, paired)

    def pool(keep=None, mass=ones, paired=False):
        return (
            component(dlt, 2, keep, mass, paired) * 0.5
            + component(lvl, 5, keep, mass, paired) * 0.25
            + component(lvl, 96, keep, mass, paired) * 0.25
        )

    def time(mass=ones, paired=False):
        return sum(fit_block(a, b, None, mass, paired) for a, b in timing) / 2

    t = time()
    e = pool()
    out = {"reference": (e + t) / 2, "eeg": e, "time": t}
    for key, mass, pair in (
        ("joint", ones, True),
        ("caps", weights, False),
        ("joint_caps", weights, True),
    ):
        s = pool(mass=mass, paired=pair)
        out[key] = (s + time(mass, pair)) / 2
        if full:
            out[key + "_eeg"] = s

    def add(k, z):
        out[k] = (t + z) / 2
        if full:
            out[k + "_eeg"] = z

    by_channel = []
    for j, c in enumerate(CHANNELS):
        single = pool(CHANNEL == j)
        by_channel.append(single)
        if full or c == "O2":
            add("only_" + c, single)
        if full:
            add("omit_" + c, pool(CHANNEL != j))
    by_channel = np.stack(by_channel, axis=-1)
    q = quality[te]
    mix = (q * by_channel).sum(-1) / np.maximum(q.sum(-1), 1e-10)
    add("dynamic", mix)
    if full:
        for key, filtered in x["filter_controls"].items():
            f = std_block(filtered, "delta", tr, te)
            g = std_block(filtered, "level", tr, te)
            fscore = (
                0.5 * component(f, 2) + 0.25 * component(g, 5) + 0.25 * component(g, 96)
            )
            add("matched_" + key, fscore)
        add("equal_channels", by_channel.mean(-1))
        add("dual5", (component(dlt, 2) + component(lvl, 5)) / 2)
    for k, parts in blocks.items():
        if not full and k not in ("asymmetry", "power_o2", "filtered_o2"):
            continue
        z = sum(ridge(*standardized(v, tr, te)) for v in parts) / 2
        add(k, z)
    return out


# Fixed menu. Always include the previous model. The QC and high frequency
# controls are excluded from model selection.
MENU = (
    "reference",
    "joint",
    "caps",
    "joint_caps",
    "only_O2",
    "dynamic",
    "asymmetry",
    "power_o2",
    "filtered_o2",
)
QUANTILES = (0.0, 0.1, 0.2, 0.3, 0.4)


def select(inner):
    return max(MENU, key=lambda k: float(auc(inner[k])))


def gate(train_scores, test_scores, q):
    if not 0 <= q < 1:
        raise ValueError("Неверная доля")
    return (
        abs(test_scores) >= np.quantile(abs(train_scores), q)
        if q
        else np.ones_like(test_scores, bool)
    )


def split(data, tr, te, d, seed):
    outer = candidate(data, tr, te, d)
    inner = {k: np.zeros((len(tr), 2)) for k in MENU}
    for a, b in KFold(4, shuffle=True, random_state=seed).split(tr):
        tmp = candidate(data, tr[a], tr[b], d, False)
        for k, values in inner.items():
            values[b] = tmp[k]
    winner = select(inner)
    outer["nested"] = outer[winner]
    keep = np.stack(
        [gate(inner["reference"], outer["reference"], q) for q in QUANTILES]
    )
    return outer, winner, keep


def run_folds(data, d, seed):
    ind = np.arange(len(d))
    outer = {}
    chosen = Counter()
    masks = np.zeros((len(QUANTILES), len(d), 2), bool)
    for j, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ind)):
        y, key, m = split(data, tr, te, d, seed + j + 1)
        chosen[key] += 1
        for k, z in y.items():
            outer.setdefault(k, np.full((len(d), 2), np.nan))[te] = z
        masks[:, te] = m
    if not all(np.isfinite(z).all() for z in outer.values()):
        raise ValueError("Нет оценки")
    return outer, dict(chosen), masks


def adaptive(data, seed):
    x, three, _, _ = data
    ids = np.flatnonzero(x["present"].all((1, 2)))
    if len(ids) < 12:
        return {}
    first = np.zeros((len(ids), 2))
    all5 = np.zeros_like(first)
    more = np.zeros_like(first, dtype=bool)
    for j, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(ids)):
        tr, te = ids[a], ids[b]
        inner = np.empty((len(a), 2))
        for f, g in KFold(4, shuffle=True, random_state=seed + j + 1).split(tr):
            inner[g] = predict_pool(three, tr[f], tr[g])
        first[b] = predict_pool(three, tr, te)
        all5[b] = predict_pool(x, tr, te)
        more[b] = ~gate(inner, first[b], 0.3)
    ok = (first >= 0) == LABEL
    later = (all5 >= 0) == LABEL
    return {
        "n": len(ids),
        "three": float(ok.mean()),
        "five": float(later.mean()),
        "adaptive": float(np.where(more, later, ok).mean()),
        "more": float(more.mean()),
        "fixed": int((more & ~ok & later).sum()),
        "lost": int((more & ok & ~later).sum()),
        "mean_tasks": float(3 + 2 * more.mean()),
    }


def coverage(scores, keep):
    right = (scores >= 0) == LABEL

    def row(m):
        return {
            "coverage": float(m.mean()),
            "n": int(m.sum()),
            "correct": int(right[m].sum()),
            "accuracy": float(right[m].mean()) if m.any() else None,
            "before": int(m[:, 0].sum()),
            "after": int(m[:, 1].sum()),
        }

    return {str(round(q * 100)): row(m) for q, m in zip(QUANTILES, keep)}


def medians(runs):
    if not runs or not runs[0]:
        return {}
    return {
        k: float(np.median([r[k] for r in runs if r[k] is not None]))
        if any(r[k] is not None for r in runs)
        else None
        for k in runs[0]
    }


def accuracy(z):
    return float(((z >= 0) == LABEL).mean())


def summarize_runs(runs, ref="reference"):
    out = {}
    for k in runs[0]:
        acc = np.array([accuracy(y[k]) for y in runs])
        baseline = np.array([accuracy(y[ref]) for y in runs])
        out[k] = {
            "accuracy": np.percentile(acc, [0, 50, 100]).tolist(),
            "auc": float(np.median([auc(y[k]) for y in runs])),
            "wins": int((acc > baseline).sum()),
            "ties": int((acc == baseline).sum()),
            "paired": float(
                np.median([(y[k][:, 1] > y[k][:, 0]).mean() for y in runs])
            ),
        }
    return out


def describe(y, d):
    out = {}
    for k, z in y.items():
        stats = compare(z, y["reference"], False)
        ok = np.isfinite(d)
        if ok.sum() > 3 and np.ptp(d[ok]) > 0 and np.ptp(np.diff(z[ok], axis=1)) > 0:
            stats["caps_rho"] = float(spearmanr(z[ok, 1] - z[ok, 0], d[ok]).statistic)
        out[k] = stats
    return out


def evaluate(raw, pairs, d, repeats=20):
    if len(pairs) != len(d) or len(pairs) < 12 or repeats < 1:
        raise ValueError("Нужны согласованные пары участников и повторные проверки")
    x = inputs(raw)
    y, chosen, m = run_folds(x, d, SEED)
    print("Основное разбиение рассчитано.", flush=True)
    result = {
        "n": len(d),
        "visits": 2 * len(d),
        "tasks": int(raw["present"].sum()),
        "matched": int(np.isfinite(d).sum()),
        "seed": SEED,
        "repeats": repeats,
        "main": describe(y, d),
        "selected": chosen,
        "coverage": coverage(y["reference"], m),
        "adaptive": adaptive(x, SEED),
    }
    runs = []
    gates = []
    adaptive_runs = []
    choices = Counter()
    for i in range(repeats):
        z, w, mask = run_folds(x, d, i)
        runs.append(z)
        choices.update(w)
        gates.append(coverage(z["reference"], mask))
        adaptive_runs.append(adaptive(x, i))
        if (i + 1) % 5 == 0:
            print("Повторные разбиения", i + 1, flush=True)
    result["repeat"] = summarize_runs(runs)
    result["selected_repeat"] = dict(choices)
    result["coverage_median"] = {q: medians([r[q] for r in gates]) for q in gates[0]}
    result["adaptive_median"] = medians(adaptive_runs)
    if adaptive_runs[0]:
        result["adaptive_wins"] = sum(r["adaptive"] > r["three"] for r in adaptive_runs)
    year = np.array(
        [[int(t[0]["date"][:4]) for t in p["tasks"]] for p in pairs.values()]
    )
    tr = np.flatnonzero(year.max(1) < year.max())
    te = np.flatnonzero(year.min(1) == year.max())
    if len(tr) >= 12 and len(te) >= 2:
        out, key, mask = split(x, tr, te, d, SEED + 1)
        result["latest"] = {
            "year": int(year.max()),
            "train": len(tr),
            "test": len(te),
            "choice": key,
            "quality": describe(out, d[te]),
            "coverage": coverage(out["reference"], mask),
        }
    # Match the same people when considering quality, without retraining on test data.
    clean = x[-1][..., 5]
    result["o2_quality"] = {}
    for name, ids in [
        ("clean", np.flatnonzero(clean.min(1) >= 0.95)),
        ("other", np.flatnonzero(clean.min(1) < 0.95)),
    ]:
        if len(ids):
            result["o2_quality"][name] = dict(
                n=len(ids),
                **{
                    k: accuracy(y[k][ids])
                    for k in ("reference", "eeg", "omit_O2", "only_O2_eeg", "qc_eeg")
                },
            )
    result["o2_matched"] = {}
    for k in (
        "omit_O2_eeg",
        "only_O2_eeg",
        "matched_low_eeg",
        "matched_high_eeg",
        "matched_wide_eeg",
    ):
        result["o2_matched"][k] = compare(
            y[k], y["eeg" if k.startswith(("only", "omit")) else "only_O2_eeg"], False
        )
    # Report the stability of the two training-only change features.
    counts = Counter()
    for seed in range(repeats):
        for tr, te in KFold(5, shuffle=True, random_state=seed).split(d):
            counts.update(int(k) for k in std_block(x[0], "delta", tr, te)[-1][:2])
    result["change_counts"] = {str(k): v for k, v in sorted(counts.items())}
    result["caps_randomization"] = randomization(x, d, y)
    return result


def randomization(data, d, scores, n=199):
    """Shuffle the known CAPS drops inside each training fold only, fixing missingness.
    This is a placebo comparison, not inference on independent samples."""
    x = data[0]
    rng = np.random.default_rng(SEED)
    z = np.zeros((n, len(d), 2))
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(d):
        parts = []
        for name, k, factor in [
            ("delta", 2, 0.25),
            ("level", 5, 0.125),
            ("level", 96, 0.125),
        ]:
            a, b, pen, rank = std_block(x, name, tr, te)
            j = rank[:k]
            parts.append((a[:, j], b[:, j], pen[:, j], factor))
        for name in ("behavior", "pauses"):
            a, b = standardized(x[name], tr, te)
            parts.append((a, b, None, 0.25))
        mass = caps_weights(d[tr])
        ok = np.isfinite(d[tr])
        for i in range(n):
            w = mass.copy()
            w[ok] = rng.permutation(mass[ok])
            z[i, te] = sum(f * fit_block(a, b, pen, w) for a, b, pen, f in parts)
    acc = ((z >= 0) == LABEL).mean((1, 2))
    return {
        "draws": n,
        "quantiles": np.percentile(acc, [2.5, 50, 97.5]).tolist(),
        "at_least_observed": int((acc >= accuracy(scores["caps"])).sum()),
    }


def run(root, workbook, output):
    with threadpool_limits(1):
        p, _ = clean(scan(root))
        raw = collect(root, p)
        result = evaluate(raw, p, changes(workbook, p))
    Path(output).mkdir(parents=True, exist_ok=True)
    save(Path(output) / "priority.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Анализ O2, парной функции потерь и весов CAPS"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(".local"))
    args = parser.parse_args()
    run(args.root, args.workbook, args.output)
