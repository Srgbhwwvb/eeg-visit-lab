"""Sensitivity checks on new individuals, using both visits as a single unit."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .benchmark import compare, fit_kernel, kernels, standardized
from .cohort import clean, save, scales, scan
from .edf import read_edf
from .extended import dataset
from .features import extract
from .followup import add_pauses, clock_seconds, models
from .phase import LABELS, means, ppc
from .short import evaluate, fixed_features
from .study import SEED, ci, folds
from .symptoms import evaluate_caps


def matched_times(tasks):
    """Fixed positions for 5 durations followed by the 4 adjacent gaps."""
    start = np.full(5, np.nan)
    duration = start.copy()
    for i, t, d in tasks:
        if i not in range(1, 6) or np.isfinite(duration[i - 1]) or d <= 0:
            raise ValueError("Проверьте номера и длительность таблиц.")
        start[i - 1], duration[i - 1] = t, d
    gap = np.diff(start) - duration[:-1]
    gap[gap <= 0] = np.nan
    return np.log(np.r_[duration, gap])


def order(a, b):
    # Positive means the geometric mean of the matched intervals is lower in B.
    delta = a - b
    mask = np.isfinite(delta)
    if not mask[:5].any():
        return None
    d = float(delta[mask].mean())
    return {
        "score": d,
        "tasks": int(mask[:5].sum()),
        "pauses": int(mask[5:].sum()),
        "ratio": float(np.exp(d)),
        "label": "B позже" if d > 1e-10 else "A позже" if d < -1e-10 else "Ничья",
    }


def collect(root, pairs):
    tasks = []
    short = []
    times = []
    rest = []
    counts = {"files": 0, "phase_valid": 0, "events": 0}
    for person, pair in pairs.items():
        p = []
        s = []
        t = []
        q = []

        def read(row, person=person):
            raw = (Path(root) / person / row["visit"] / row["name"]).read_bytes()
            r = read_edf(raw)
            signal, _ = ppc(r.samples, np.array(extract(r, True)["valid"]))
            signal[(np.isfinite(signal).all(2).sum(0) < 3)[None, :].repeat(6, 0)] = (
                np.nan
            )
            return r, signal, clock_seconds(raw)

        for group, quiet in zip(pair["tasks"], pair["rest"]):
            signals = []
            crops = []
            timings = []
            for row in group:
                r, z, clock = read(row)
                counts["files"] += 1
                counts["events"] += r.events
                counts["phase_valid"] += int(np.isfinite(z[:, 0]).any())
                signals.append(z)
                crop = fixed_features(r)
                if crop is not None:
                    crops.append((int(row["task"]), crop))
                timings.append((int(row["task"]), clock, r.samples.shape[1]))
            p.append(means(np.stack(signals)))
            s.append(crops)
            t.append(matched_times(timings))
            q.append(
                read(quiet[0])[1] if len(quiet) == 1 else np.full_like(p[-1], np.nan)
            )
        tasks.append(p)
        short.append(s)
        times.append(t)
        rest.append(q)
    return np.array(tasks), short, np.array(times), np.array(rest), counts


def phase_summary(values):
    outputs = {}
    per_visit = means(values, 2)
    per_person = means(per_visit, 1)
    for label, v in zip(LABELS, per_person.transpose(1, 0, 2)):
        v = v[np.isfinite(v).all(1)]
        if len(v) < 2:
            continue
        d = v[:, 1] - (v[:, 0] + v[:, 2]) / 2
        sample = np.random.default_rng(SEED).integers(0, len(d), (4000, len(d)))
        outputs[label] = {
            "n": len(v),
            "ppc": v.mean(0).tolist(),
            "delta": float(d.mean()),
            "ci": ci(d[sample].mean(1)),
        }
    return outputs


def validate(blocks, pairs, times):
    n = len(pairs)
    years = np.array([int(p["tasks"][0][0]["date"][:4]) for p in pairs.values()])
    out = {}
    with threadpool_limits(1):
        for paired in (False, True):
            pred = {}
            for tr, te in folds(n):
                base = models(blocks, tr, te, paired)
                a, b = standardized(blocks["phase"], tr, te)
                _, k, h = next(kernels(a, b))
                phase = fit_kernel(k, h, 5, paired)
                checks = {
                    "phase": phase,
                    "protocol": base["protocol"],
                    "with_eeg": base["protocol_shape"],
                    "with_phase": (2 * base["protocol"] + phase) / 3,
                    "original": base["original"],
                }
                for key, val in checks.items():
                    pred.setdefault(key, np.zeros((n, 2)))[te] = val
            if paired:
                diff = times[:, 0] - times[:, 1]
                for name, values in [
                    ("matched_time", diff[:, :5]),
                    ("matched_all", diff),
                ]:
                    result = means(values, 1)
                    if not np.isfinite(result).all():
                        raise ValueError("Нет общих номеров заданий.")
                    pred[name] = np.stack([-result, result], 1)
                    out[name + "_by_year"] = {
                        str(year): {
                            "n": int((years == year).sum()),
                            "correct": int((result[years == year] > 0).sum()),
                            "ties": int((result[years == year] == 0).sum()),
                        }
                        for year in sorted(set(years))
                    }
            key = "pair" if paired else "visit"
            out[key] = {
                k: compare(v, pred["protocol"], paired) for k, v in pred.items()
            }
            if paired:
                out["matched_gain"] = compare(
                    pred["matched_all"], pred["matched_time"], True
                )
    return out


def run(root, output, workbook=None):
    records = scan(root)
    pairs, _ = clean(records)
    if len(pairs) < 10:
        raise ValueError("Недостаточно пригодных пар.")
    blocks = dataset(root, pairs)
    add_pauses(blocks, root, pairs)
    data, rows, times, rest, counts = collect(root, pairs)
    from .longitudinal import stability
    from .replay import build

    heldout = []
    short, model = evaluate(rows, heldout)
    contrast = data[:, :, :, :, 1] - data[:, :, :, :, [0, 2]].mean(-1)
    blocks["phase"] = np.concatenate((contrast, data[:, :, :, :, 1]), axis=-1).reshape(
        len(data), 2, -1
    )
    report = {
        "counts": counts,
        "stability": stability(pairs),
        "short": short,
        "phase": phase_summary(data),
        "rest": phase_summary(rest),
        "validation": validate(blocks, pairs, times),
    }
    if workbook:
        matched, _ = scales(workbook, pairs)
        report["caps"] = evaluate_caps(blocks, pairs, matched)
    Path(output).mkdir(exist_ok=True, parents=True)
    save(Path(output) / "verification.json", report)
    save(Path(output) / "short.json", model)
    replay = build(pairs, blocks, rows, heldout)
    replay["blocked"] = {
        r["digest"]: (
            "Точная копия из исходного набора. Прогноз исключён."
            if r["duplicate"]
            else "В исходном наборе это запись покоя. Доступна проверка качества."
        )
        for r in records
        if r.get("digest") and (r["duplicate"] or r["task"] == "Покой")
    }
    save(Path(output) / "replay.json", replay)
    return report
