"""Subject-held-out comparisons of repeated Schulte tasks and the resting condition."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .benchmark import compare, standardized
from .cohort import clean, save, scan
from .edf import FS, read_edf
from .extended import summarize
from .features import extract
from .followup import add_pauses
from .recheck import features
from .refine import changes, ridge, score_rank
from .study import SEED, auc


def observations(rec):
    """Regional power and mobility each second. Missing seconds are chain boundaries."""
    ok = np.asarray(extract(rec, True)["valid"])
    x = rec.samples - rec.samples.mean(-1, keepdims=True)
    spec = abs(np.fft.rfft(x * np.hanning(FS), axis=2)) ** 2
    total = spec[:, :, 2:40].sum(-1) + 1e-10
    bands = [
        np.log((spec[:, :, a:b].sum(-1) + 1e-10) / total)
        for a, b in [(4, 8), (8, 13), (13, 30)]
    ]
    bands.append(np.log((np.diff(x, axis=-1).std(-1) + 1e-9) / (x.std(-1) + 1e-9)))
    f = np.stack(bands, axis=2)
    f[~ok] = np.nan
    zones = [summarize(f[[i, 5 - i]], axis=0) for i in range(3)]
    y = np.concatenate(zones, axis=1)
    y[ok.sum(0) < 4] = np.nan
    return y


def durations(tasks):
    t = np.log([r["seconds"] for r in sorted(tasks, key=lambda r: int(r["task"]))])
    return np.array(
        [
            np.median(t),
            np.min(t),
            np.max(t),
            np.std(t),
            t[0] - np.median(t[1:]),
            t[-1] - t[0],
            np.median(abs(np.diff(t))),
        ]
    )


def collect(root, pairs):
    def read(row):
        rec = read_edf(
            (Path(root) / row["person"] / row["visit"] / row["name"]).read_bytes()
        )
        if rec.digest != row["digest"]:
            raise ValueError("Запись изменилась после формирования выборки.")
        return rec

    n = len(pairs)
    longest = max(
        row["seconds"]
        for pair in pairs.values()
        for tasks in pair["tasks"]
        for row in tasks
    )
    windows = np.full((n, 2, 5, 2, 96), np.nan)
    rest = np.full((n, 2, 2, 96), np.nan)
    present = np.zeros((n, 2, 5), bool)
    signals = np.full((n, 2, 5, longest, 12), np.nan, dtype="f")
    behavior = np.zeros((n, 2, 7))
    for i, pair in enumerate(pairs.values()):
        for j, tasks in enumerate(pair["tasks"]):
            behavior[i, j] = durations(tasks)
            for row in tasks:
                k = int(row["task"]) - 1
                rec = read(row)
                present[i, j, k] = True
                windows[i, j, k] = features(rec)["temporal"]
                signals[i, j, k, : row["seconds"]] = observations(rec)
            quiet = pair["rest"][j]
            if len(quiet) == 1 and quiet[0]["seconds"] >= 20:
                rest[i, j] = features(read(quiet[0]))["temporal"]
    data = {
        "delta": windows[:, :, :, 1] - windows[:, :, :, 0],
        "level": windows.mean(3),
        "rest_delta": rest[:, :, 1] - rest[:, :, 0],
        "rest_level": rest.mean(2),
        "present": present,
        "signals": signals,
        "behavior": behavior,
    }
    add_pauses(data, root, pairs)
    return data


def chains(obs):
    """Pack each valid second exactly once, with edges only inside contiguous runs."""
    ok = np.isfinite(obs).all(-1)
    rows, times = np.nonzero(ok)
    pos = np.full(ok.shape, -1, int)
    pos[rows, times] = np.arange(len(rows))
    prev = np.full(len(rows), -1, int)
    active = times > 0
    prev[active] = pos[rows[active], times[active] - 1]
    ix = np.flatnonzero(prev >= 0)
    order = ix[np.argsort(times[ix], kind="stable")]
    levels = np.split(order, np.flatnonzero(np.diff(times[order])) + 1)
    return obs[ok].astype(float), rows, prev, levels


def posterior(x, prev, levels, model):
    """Scaled forward-backward recursion for a diagonal Gaussian HMM."""
    mu, var, init, trans = model
    z = -0.5 * (
        (x * x) @ (1 / var).T
        - 2 * x @ (mu / var).T
        + (np.log(var) + mu * mu / var).sum(1)
    )
    emission = np.exp(z - z.max(1, keepdims=True))
    forward = emission * init
    scale = forward.sum(1)
    forward /= scale[:, None]
    for curr in levels:
        v = (forward[prev[curr]] @ trans) * emission[curr]
        scale[curr] = v.sum(1)
        forward[curr] = v / scale[curr, None]
    back = np.ones_like(forward)
    for curr in levels[::-1]:
        y = emission[curr] * back[curr] / scale[curr, None]
        back[prev[curr]] = y @ trans.T
    valid = prev >= 0
    right = emission[valid] * back[valid] / scale[valid, None]
    left = forward[prev[valid]]
    return forward * back, left, right


def fit_hmm(obs, k=3, iterations=12):
    x, _, prev, levels = chains(obs)
    if len(x) < k * 5:
        raise ValueError("Недостаточно чистых секунд.")
    center = x.mean(0)
    spread = np.maximum(x.std(0), 1e-6)
    x = np.clip((x - center) / spread, -4, 4)
    # Seed means along the training principal axis, without visit labels.
    axis = np.linalg.eigh(x.T @ x)[1][:, -1]
    groups = np.array_split(np.argsort(x @ axis), k)
    mu = np.stack([x[ix].mean(0) for ix in groups])
    model = (mu, np.ones_like(mu), np.ones(k) / k, 0.8 * np.eye(k) + 0.2 / k)
    for _ in range(iterations):
        post, left, right = posterior(x, prev, levels, model)
        mass = post.sum(0)[:, None] + 1e-12
        mu = post.T @ x / mass
        var = np.maximum(post.T @ (x * x) / mass - mu**2, 0.05)
        init = post[prev < 0].sum(0) + 0.5
        trans = (left.T @ right) * model[3] + 0.5
        model = mu, var, init / init.sum(), trans / trans.sum(1, keepdims=True)
    return center, spread, model


def hmm_features(obs, params):
    center, spread, model = params
    x, rows, prev, levels = chains(obs)
    n = len(obs)
    k = len(model[2])
    if len(x) == 0:
        return np.full((n, k * k + 2 * k), np.nan)
    post, left, right = posterior(
        np.clip((x - center) / spread, -4, 4), prev, levels, model
    )

    def by_task(a, idx):
        out = np.zeros((n, a.shape[1]))
        np.add.at(out, idx, a)
        return out

    mass = by_task(post, rows)
    occ = mass / np.maximum(mass.sum(1, keepdims=True), 1)
    joint = left[:, :, None] * model[3] * right[:, None, :]
    count = by_task(joint.reshape(-1, k * k), rows[prev >= 0]).reshape(n, k, k)
    starts = by_task(post[prev < 0], rows[prev < 0])
    entries = starts + count.sum(1) - np.diagonal(count, axis1=1, axis2=2)
    dwell = np.log1p(mass / np.maximum(entries, 1e-6))
    prob = (count + 0.5) / (count.sum(2, keepdims=True) + k * 0.5)
    result = np.hstack([occ, dwell, prob.reshape(n, -1)])
    result[np.bincount(rows, minlength=n) < 5] = np.nan
    return result


def hmm_tasks(x, tr):
    h = x["signals"]
    flat = h.reshape(-1, *h.shape[-2:])
    train = h[tr].reshape(-1, *h.shape[-2:])
    params = fit_hmm(train)
    out = hmm_features(flat, params).reshape(*h.shape[:3], -1)
    return out


def trend(values):
    """Least-squares trend by true table number. Do not close gaps in task order."""
    t = np.arange(1.0, 6.0)[None, None, :, None]
    mask = np.isfinite(values)
    count = mask.sum(2)
    mean = (mask * t).sum(2) / np.maximum(count, 1)
    u = mask * (t - mean[:, :, None, :])
    slope = (u * np.nan_to_num(values)).sum(2) / np.maximum((u * u).sum(2), 1e-10)
    return np.where(count >= 2, slope, np.nan)


def prepare(x):
    delta = x["delta"]
    level = x["level"]
    d = summarize(delta, axis=2)
    l = summarize(level, axis=2)
    return dict(
        **x,
        visit=d,
        mean_level=l,
        trend=np.concatenate([trend(delta), trend(level)], axis=-1),
        rest_shift=l - x["rest_level"],
        rest_change=d - x["rest_delta"],
    )


def scaled_values(z, params):
    m, s, c, v = (np.asarray(params[key]) for key in ("median", "mad", "center", "std"))
    return (np.clip((np.where(np.isfinite(z), z, m) - m) / s, -4, 4) - c) / v


def pooled_views(tasks):
    """The full visit, symmetric split A (1,5), symmetric split B (2,4)."""
    return np.stack(
        [
            summarize(tasks[:, :, ids], axis=2)
            for ids in ([0, 1, 2, 3, 4], [0, 4], [1, 3])
        ],
        axis=2,
    )


def view_penalty(z, mask, center):
    deviations = z - center[:, :, None]
    n = np.maximum(mask.sum(2), 1)
    return (deviations * np.sqrt(mask / n[:, :, None])[..., None]).reshape(
        -1, z.shape[-1]
    )


def consistent(x, tr, te):
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    a, params = standardized(x["visit"], tr, te, parameters=True)
    rank = score_rank(a)
    target = np.tile([-1.0, 1], len(tr))
    z = scaled_values(x["delta"][tr], params)
    d = view_penalty(z, x["present"][tr], a.reshape(len(tr), 2, -1))
    v = scaled_values(x["views"][te], params)
    out = {}
    for k in (2, 5, 96):
        ix = rank[:k]
        y = a[:, ix]
        g = y.T @ y + 5 * k * np.eye(k)
        agreement = d[:, ix].T @ d[:, ix]
        for tag, lmb in [("base", 0.0), ("consistent", 1.0)]:
            coef = np.linalg.solve(g + lmb * agreement, y.T @ target)
            out[tag + str(k)] = (v[..., ix] @ coef) / max(np.std(y @ coef), 1e-8)
    return out


def contrast_loss(w, x, mask, temperature=0.25):
    """Supervised contrastive objective, candidates restricted to the same person."""
    x = x.reshape(len(x), 10, -1)
    weights = w.reshape(x.shape[-1], -1)
    h = x @ weights
    norm = np.sqrt((h * h).sum(-1, keepdims=True) + 1e-6)
    u = h / norm
    sim = (u @ u.swapaxes(1, 2)) / temperature
    valid = mask.reshape(-1, 10)
    visit = np.arange(10) // 5
    positive = visit[:, None] == visit[None, :]
    allowed = valid[:, None, :] & ~np.eye(10, dtype=bool)
    pos = allowed & positive
    target = pos / np.maximum(pos.sum(-1, keepdims=True), 1)
    exp = np.exp(sim) * allowed
    total = exp.sum(2, keepdims=True)
    prob = exp / np.maximum(total, 1e-12)
    # A visit contributes 1/(2*n) irrespective of the number of tasks.
    mass = (mask / np.maximum(mask.sum(-1, keepdims=True), 1)).reshape(-1, 10, 1) / (
        2 * len(x)
    )
    value = (
        mass
        * (np.log(np.maximum(total, 1e-12)) - (sim * target).sum(-1, keepdims=True))
    ).sum()
    grad = mass * (prob - target) / temperature
    gu = (grad + grad.swapaxes(1, 2)) @ u
    gh = (gu - u * (gu * u).sum(-1, keepdims=True)) / norm
    gw = (x.swapaxes(1, 2) @ gh).sum(0)
    return value + 0.001 * (w @ w), gw.ravel() + 0.002 * w


def contrastive(x, tr, te, seed=SEED):
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    _, params = standardized(x["visit"], tr, te, parameters=True)
    z = scaled_values(x["delta"], params)
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(z.shape[-1], 8)) / np.sqrt(z.shape[-1])
    fit = minimize(
        contrast_loss,
        start.ravel(),
        args=(z[tr], x["present"][tr]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 45},
    )
    if not np.isfinite(fit.fun):
        raise ValueError("Ошибка контрастивного обучения.")
    h = z @ fit.x.reshape(start.shape)
    h = h / np.sqrt((h * h).sum(-1, keepdims=True) + 1e-6)
    h[~x["present"]] = np.nan
    return h


def generic_views(tasks, tr, te):
    views = pooled_views(tasks)
    a, params = standardized(views[:, :, 0], tr, te, parameters=True)
    b = scaled_values(views[te], params)
    coef = np.linalg.solve(
        a.T @ a + np.eye(a.shape[1]) * 5 * a.shape[1],
        a.T @ np.tile([-1.0, 1.0], len(tr)),
    )
    return (b @ coef) / max(np.std(a @ coef), 1e-8)


def add_views(x):
    return dict(
        **x, views=pooled_views(x["delta"]), level_views=pooled_views(x["level"])
    )


def family(x, tr, te):
    """Fixed linear candidates for the inner contest. The rest condition is separate."""
    delta = consistent(x, tr, te)
    level = consistent(
        {**x, "delta": x["level"], "visit": x["mean_level"], "views": x["level_views"]},
        tr,
        te,
    )
    timing = sum(ridge(*standardized(x[k], tr, te)) for k in ("behavior", "pauses")) / 2
    v = {
        k: delta[k]
        for k in (
            "base2",
            "base5",
            "base96",
            "consistent2",
            "consistent5",
            "consistent96",
        )
    }
    for size in ("5", "96"):
        v["level" + size] = level["consistent" + size]
        v["dual" + size] = (delta["consistent2"] + level["consistent" + size]) / 2
        v["plain" + size] = (delta["base2"] + level["base" + size]) / 2
    v["pool"] = (v["dual5"] + v["dual96"]) / 2
    return v, timing


CANDIDATES = ("base2", "consistent2", "plain5", "dual5", "plain96", "dual96", "pool")


def inner(x, tr, seed):
    """Winner by validation AUC and nonnegative ridge stacking from inner predictions."""
    from scipy.optimize import nnls

    scores = {}
    for i, j in KFold(4, shuffle=True, random_state=seed).split(tr):
        views, time = family(x, tr[i], tr[j])
        for k, r in {"time": time, **{k: v[:, :, 0] for k, v in views.items()}}.items():
            scores.setdefault(k, np.empty((len(tr), 2)))[j] = r
    eeg = max(CANDIDATES, key=lambda k: float(auc(scores[k])))
    combined = max(
        ("time", *CANDIDATES), key=lambda k: float(auc(scores[k] + scores["time"]))
    )
    design = np.stack(
        [scores[k].ravel() for k in ("time", "consistent2", "level5", "level96")],
        axis=1,
    )
    w = nnls(
        np.vstack([design, np.sqrt(len(tr) * 0.2) * np.eye(4)]),
        np.r_[np.tile([-1.0, 1], len(tr)), np.zeros(4)],
    )[0]
    return eeg, combined, w / max(w.sum(), 1e-8)


def rest_scores(x, tr, te):
    out = {}
    a, _ = standardized(x["visit"], tr, te)
    rank = score_rank(a)
    for k in ("rest_change", "rest_shift"):
        a, b = standardized(x[k], tr, te)
        out[k] = ridge(a, b)
        for tag, ix in [("two", score_rank(a)[:2]), ("matched", rank[:2])]:
            out[k + "_" + tag] = ridge(a[:, ix], b[:, ix])
    return out


def fold(x, tr, te, seed, aux=True, nested=True, rest=False):
    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    v, t = family(x, tr, te)
    additional = {}
    if aux:
        v["hmm"] = generic_views(hmm_tasks(x, tr), tr, te)
        v["contrast"] = generic_views(contrastive(x, tr, te), tr, te)
        v["hmm_mix"] = 0.75 * v["consistent2"] + 0.25 * v["hmm"]
        scores = standardized(x["trend"], tr, te)
        additional["trend"] = ridge(*scores)
    if rest:
        additional.update(rest_scores(x, tr, te))
    eeg = {k: r[:, :, 0] for k, r in v.items()}
    eeg.update(additional)
    out = {"time": t, **eeg, **{"plus_" + k: (r + t) / 2 for k, r in eeg.items()}}
    if nested:
        eeg_key, comb_key, w = inner(x, tr, seed)
        out["nested_eeg"] = out[eeg_key]
        out["nested_combined"] = t if comb_key == "time" else out["plus_" + comb_key]
        out["stack"] = sum(
            w[i] * out[k]
            for i, k in enumerate(("time", "consistent2", "level5", "level96"))
        )
    return out, v


def cross(x, index, seed=SEED, loo=False, **options):
    n = len(index)
    scores = {}
    splits = {}
    for j, (a, b) in enumerate(
        KFold(n if loo else 5, shuffle=True, random_state=seed).split(index)
    ):
        out, v = fold(x, index[a], index[b], seed + j + 1, **options)
        for k, r in out.items():
            scores.setdefault(k, np.full((n, 2), np.nan))[b] = r
        for k, r in v.items():
            splits.setdefault(k, np.full((n, 2, 2), np.nan))[b] = r[:, :, 1:]
    if not all(np.isfinite(r).all() for r in scores.values()):
        raise ValueError("Неполные прогнозы.")
    return scores, splits


def consistency(views):
    a, b = views[:, :, 0], views[:, :, 1]
    aa, bb = a >= 0, b >= 0
    observed = (aa == bb).mean()
    expected = aa.mean() * bb.mean() + (1 - aa.mean()) * (1 - bb.mean())
    return {
        "visits": a.size,
        "different": int((aa != bb).sum()),
        "kappa": float((observed - expected) / max(1 - expected, 1e-9)),
        "direction_same": int(((a[:, 1] - a[:, 0]) * (b[:, 1] - b[:, 0]) > 0).sum()),
        "positive_a": int(aa.sum()),
        "positive_b": int(bb.sum()),
        "accuracy_a": float((aa == [False, True]).mean()),
        "accuracy_b": float((bb == [False, True]).mean()),
    }


def is_combined(k):
    return k.startswith("plus_") or k in ("time", "stack", "nested_combined")


def stats(scores, d=None, keys=None):
    results = {}
    for k in keys or scores:
        z = scores[k]
        ref = "plus_base2" if is_combined(k) else "base2"
        r = compare(z, scores[ref], False)
        if d is not None and np.isfinite(d).sum() >= 5:
            take = np.isfinite(d)
            shift = z[take, 1] - z[take, 0]
            rho = spearmanr(shift, d[take]).statistic
            r["caps_n"] = int(take.sum())
            r["caps_rho"] = float(rho) if np.isfinite(rho) else None
        results[k] = r
    return results


def repeat_stats(runs):
    ans = {}
    for k in runs[0][0]:
        ref = "plus_base2" if is_combined(k) else "base2"

        def correct(m):
            return float(np.mean((m >= 0) == [False, True]))

        acc = [correct(s[k]) for s, v in runs]
        base = [correct(s[ref]) for s, v in runs]
        a = [float(auc(s[k])) for s, v in runs]
        ans[k] = {
            "accuracy": np.percentile(acc, [0, 50, 100]).tolist(),
            "auc": np.percentile(a, [0, 50, 100]).tolist(),
            "wins": int(np.sum(np.array(acc) > base)),
            "ties": int(np.sum(np.array(acc) == base)),
        }
        if k in runs[0][1]:
            ans[k]["disagree"] = np.percentile(
                [v[k]["different"] for s, v in runs], [0, 50, 100]
            ).tolist()
    return ans


def evaluate(data, pairs, d=None, repeats=20):
    x = add_views(prepare(data))
    ids = np.arange(len(pairs))
    complete = x["present"].all((1, 2))
    quiet = ids[np.isfinite(x["rest_level"]).any(2).all(1)]

    def check(index, **opts):
        z, v = cross(x, index, **opts)
        agreement = (
            {k: consistency(a[complete[index]]) for k, a in v.items()}
            if complete[index].any()
            else {}
        )
        return z, agreement

    res = {
        "n": len(ids),
        "complete": int(complete.sum()),
        "with_rest": len(quiet),
        "repeats": repeats,
    }
    o, st = check(ids)
    res["main"] = stats(o, d)
    res["agreement"] = st
    print("Основное разбиение рассчитано.", flush=True)
    runs = [check(ids, seed=i) for i in range(repeats)]
    res["repeat"] = repeat_stats(runs)
    focus = [
        "time",
        "base2",
        "base5",
        "plus_base2",
        "dual5",
        "dual96",
        "pool",
        "plus_dual5",
        "plus_dual96",
        "plus_pool",
        "nested_eeg",
        "nested_combined",
        "stack",
    ]
    averaged = {k: np.mean([s[k] for s, _ in runs], axis=0) for k in focus}
    res["averaged_oof"] = stats(averaged, d, focus)
    # O2 corresponds to the last 8 medians and last 8 deviations. Mask them
    # before fitting the feature selector; preserve the original ridge scaling.
    masked = dict(data)
    for k in ("delta", "level", "rest_delta", "rest_level"):
        masked[k] = data[k].copy()
        masked[k][..., np.arange(96) % 48 >= 40] = np.nan
    omitted, _ = cross(add_views(prepare(masked)), ids, aux=False)
    res["without_o2"] = stats(omitted, d, focus)
    print("Повторные разбиения рассчитаны.", flush=True)
    if len(quiet) >= 12:
        o, _ = check(quiet, aux=False, nested=False, rest=True)
        res["rest"] = stats(
            o,
            None if d is None else d[quiet],
            ["base2", "base96", "plus_base2", "plus_base96", "time"]
            + [k for k in o if "rest_" in k],
        )
        res["rest_repeat"] = repeat_stats(
            [
                check(quiet, seed=i, aux=False, nested=False, rest=True)
                for i in range(repeats)
            ]
        )
    loo, _ = check(ids, loo=True, aux=False)
    res["loo"] = stats(loo, d, focus)
    year = np.array(
        [[int(t[0]["date"][:4]) for t in p["tasks"]] for p in pairs.values()]
    )
    tr = ids[year.max(1) < year.max()]
    te = ids[year.min(1) == year.max()]
    if len(tr) >= 12 and len(te) >= 2:
        value, _ = fold(x, tr, te, SEED + 1)
        res["latest"] = {
            "year": int(year.max()),
            "train": len(tr),
            "test": len(te),
            "quality": stats(value, None, focus + ["hmm", "contrast", "trend"]),
        }
    for key, mask in [
        ("complete_group", complete),
        (
            "no_overlap",
            [
                all(r["seconds"] >= 40 for t in p["tasks"] for r in t)
                for p in pairs.values()
            ],
        ),
        ("strict", [p["strict"] for p in pairs.values()]),
    ]:
        if sum(mask) >= 12:
            val, _ = check(ids[mask], aux=False)
            res[key] = stats(val, None, focus)
    return res


def run(root, workbook=None, output=Path(".local")):
    with threadpool_limits(1):
        pairs, _ = clean(scan(root))
        if len(pairs) < 12:
            raise ValueError("Недостаточно пар.")
        data = collect(root, pairs)
        d = changes(workbook, pairs) if workbook else None
        r = evaluate(data, pairs, d)
    Path(output).mkdir(parents=True, exist_ok=True)
    save(Path(output) / "repeated.json", r)
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение прогнозов по повторным заданиям"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".local"))
    args = parser.parse_args()
    run(args.root, args.workbook, args.output)
