"""Exploratory follow-up. Protocol timing is explicitly separated from EEG."""

import itertools
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .benchmark import benchmark, compare, fit_kernel, kernels, objective, standardized
from .cohort import clean, save, scan
from .edf import read_edf
from .extended import dataset, represent, visit
from .features import extract
from .study import SEED, auc, differences, predict, train


def pause_features(tasks):
    """Only adjacent Schulte tasks count. Times are seconds within the same day."""
    # (task number, start second, duration)
    tasks = sorted(tasks)
    gaps = [
        j - i - d
        for (a, i, d), (b, j, _) in itertools.pairwise(tasks)
        if b == a + 1 and j > i + d
    ]
    if not gaps:
        return np.full(3, np.nan)
    return np.log([np.median(gaps), min(gaps), max(gaps)])


def clock_seconds(header):
    try:
        start = datetime.strptime(header[176:184].decode(), "%H.%M.%S")
    except (ValueError, UnicodeError):
        return np.nan
    return 3600 * start.hour + 60 * start.minute + start.second


def add_pauses(blocks, root, pairs):
    def item(r):
        with (Path(root) / r["person"] / r["visit"] / r["name"]).open("rb") as f:
            start = clock_seconds(f.read(184))
        return (
            int(r["task"]),
            start,
            r["seconds"],
        )

    blocks["pauses"] = np.array(
        [
            [pause_features([item(r) for r in t]) for t in pair["tasks"]]
            for pair in pairs.values()
        ]
    )


def models(blocks, tr, te, paired):
    base = blocks["baseline"]
    if paired:
        base = differences(base)
    ans = {"original": predict(train(base[tr]), base[te])}
    for name in ("shape", "absolute", "behavior", "pauses"):
        a, b = standardized(blocks[name], tr, te)
        use_rbf = name == "absolute"
        _, K, H = list(kernels(a, b))[int(use_rbf)]
        ans[name] = fit_kernel(K, H, 0.3 if use_rbf else 5.0, paired)
    ans["eeg"] = (ans["absolute"] + ans["shape"]) / 2
    ans["combo"] = (ans["eeg"] + ans["behavior"]) / 2
    ans["linear"] = (ans["shape"] + ans["behavior"]) / 2
    ans["protocol"] = (ans["behavior"] + ans["pauses"]) / 2
    ans["protocol_shape"] = (ans["shape"] + ans["behavior"] + ans["pauses"]) / 3
    ans["protocol_eeg"] = (ans["eeg"] + ans["behavior"] + ans["pauses"]) / 3
    return ans


def cv_scores(blocks, idx, paired, seed):
    out = {}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(idx):
        for k, v in models(blocks, idx[tr], idx[te], paired).items():
            out.setdefault(k, np.zeros((len(idx), 2)))[te] = v
    return out


def report(scores, paired, additional):
    answer = {}
    for name, s in scores.items():
        stats = compare(s, scores["original"], paired)
        if additional:
            others = [r[name] for r in additional]
            acc = [
                objective(v, True) if paired else np.mean((v >= 0) == [False, True])
                for v in others
            ]
            stats["repeat_accuracy_min_median_max"] = np.percentile(
                acc, [0, 50, 100]
            ).tolist()
            if not paired:
                stats["repeat_auc_min_median_max"] = np.percentile(
                    [auc(v) for v in others], [0, 50, 100]
                ).tolist()
        if name in ("combo", "linear", "protocol_eeg", "protocol_shape"):
            comparator = "protocol" if name.startswith("protocol_") else "behavior"
            test = compare(s, scores[comparator], paired)
            stats["vs_" + comparator] = {
                k: v for k, v in test.items() if k.startswith("delta")
            }
        answer[name] = stats
    return answer


def followup(blocks, pairs, repeats=20):
    n = len(pairs)
    years = np.array([int(p["tasks"][0][0]["date"][:4]) for p in pairs.values()])
    subsets = {
        "main": np.arange(n),
        "strict": np.flatnonzero([p["strict"] for p in pairs.values()]),
        "complete": np.flatnonzero(
            [all(len(t) == 5 for t in p["tasks"]) for p in pairs.values()]
        ),
    }
    results = {}
    valid = np.isfinite(blocks["pauses"][:, :, 0]).all(1)
    subsets["observed_pauses"] = np.flatnonzero(valid)
    change = np.diff(blocks["pauses"][valid, :, 0], axis=1).ravel()
    results["pauses"] = {
        "complete": int(valid.sum()),
        "shorter": int((change < 0).sum()),
        "ties": int((change == 0).sum()),
        "longer": int((change > 0).sum()),
    }
    with threadpool_limits(1):
        for name, idx in subsets.items():
            if len(idx) < 10:
                continue
            for paired in (False, True):
                scores = cv_scores(blocks, idx, paired, SEED)
                additional = [cv_scores(blocks, idx, paired, i) for i in range(repeats)]
                results[name + ("_pair" if paired else "")] = report(
                    scores, paired, additional
                )
        for year in sorted(set(years)):
            tr, te = np.flatnonzero(years != year), np.flatnonzero(years == year)
            if min(len(tr), len(te)) < 10:
                continue
            for paired in (False, True):
                scores = models(blocks, tr, te, paired)
                results[f"year_{year}" + ("_pair" if paired else "")] = report(
                    scores, paired, []
                )
    return results


def run(root, output):
    pairs, _ = clean(scan(root))
    if len(pairs) < 10:
        raise ValueError("Нужно не менее десяти пригодных пар.")
    blocks = dataset(root, pairs)
    add_pauses(blocks, root, pairs)
    result = {
        "nested": dict(benchmark(blocks, pairs)),
        "exploratory": followup(blocks, pairs),
    }
    Path(output).mkdir(exist_ok=True, parents=True)
    save(Path(output) / "benchmark.json", result)
    save(Path(output) / "experimental.json", export_linear(blocks))
    return result


LINEAR = ("shape", "behavior", "pauses")


def export_linear(blocks):
    """Primal form of the linear kernels. No training examples in the exported file."""
    fits = {}
    for name in LINEAR:
        x = blocks[name]
        a, config = standardized(
            x, np.arange(len(x)), np.array([], dtype=int), parameters=True
        )
        for paired, key in [(False, "visit"), (True, "pair")]:
            z = a[1::2] - a[::2] if paired else a - a.mean(0)
            y = np.ones(len(z)) if paired else np.tile([-1.0, 1.0], len(x))
            d = z.shape[1]
            w = np.linalg.solve(z.T @ z + 5.0 * d * np.eye(d), z.T @ y)
            w /= max(np.sqrt(np.mean((z @ w) ** 2)), 1e-8)
            config[key] = w.tolist()
            config[key + "_offset"] = 0.0 if paired else float(-a.mean(0) @ w)
        fits[name] = config
    return fits


def evaluate_linear(model, visits):
    if len(visits) not in (1, 2):
        raise ValueError("Ожидаются один или два визита.")
    key = "visit" if len(visits) == 1 else "pair"
    outputs = {}
    for name in LINEAR:
        m = model[name]
        x = np.stack([v[name] for v in visits])
        if name == "pauses" and not np.isfinite(x).all():
            continue
        med = np.array(m["median"])
        z = np.clip((np.where(np.isfinite(x), x, med) - med) / m["mad"], -4, 4)
        z = (z - m["center"]) / m["std"]
        row = z[0] if key == "visit" else z[1] - z[0]
        outputs[name] = float(row @ m[key] + m[key + "_offset"])
    outputs["linear"] = (outputs["shape"] + outputs["behavior"]) / 2
    if "pauses" in outputs:
        outputs["protocol"] = (outputs["behavior"] + outputs["pauses"]) / 2
        outputs["protocol_shape"] = (
            outputs["shape"] + outputs["behavior"] + outputs["pauses"]
        ) / 3
    return outputs


def infer(paths, model):
    if not model:
        raise ValueError("Сначала выполните benchmark.")
    if len(paths) not in (1, 2):
        raise ValueError("Укажите папку визита или две папки одного человека.")
    seen = set()
    visits = []
    for path in paths:
        features = []
        timing = []
        dates = set()
        numbers = set()
        for file in sorted(Path(path).iterdir()):
            if (
                file.stem not in ("1", "2", "3", "4", "5")
                or file.suffix.lower() not in ("", ".edf")
                or not file.is_file()
            ):
                continue
            raw = file.read_bytes()
            r = read_edf(raw)
            if r.digest in seen or file.stem in numbers:
                raise ValueError("Повтор записи или номера таблицы.")
            seen.add(r.digest)
            numbers.add(file.stem)
            if extract(r)["error"]:
                continue
            dates.add(r.date)
            features.append(represent(r))
            timing.append((int(file.stem), clock_seconds(raw), r.samples.shape[1]))
        if len(dates) != 1 or len(features) < 3:
            raise ValueError(
                "Для каждого визита нужны 3–5 пригодных таблиц за один день."
            )
        visits.append({**visit(features), "pauses": pause_features(timing)})
    predictions = evaluate_linear(model, visits)
    labels = ("До", "После") if len(visits) == 1 else ("A позже", "B позже")
    names = {
        "shape": "Форма спектра и асимметрия",
        "behavior": "Время решения",
        "linear": "ЭЭГ и время решения",
        "pauses": "Паузы",
        "protocol": "Время и паузы без ЭЭГ",
        "protocol_shape": "ЭЭГ, время и паузы",
    }
    return {
        "предупреждение": "Разведочный анализ этапа обследования. Не применять для диагностики и оценки эффекта лечения. Баллы не являются вероятностями.",
        "достаточно данных о паузах": "pauses" in predictions,
        "результаты": {
            names[k]: {
                "ответ": labels[int(v > 0)] if abs(v) > 1e-9 else "Ничья",
                "балл": round(v, 5),
            }
            for k, v in predictions.items()
        },
    }
