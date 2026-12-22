"""Exploratory EEG representations. No labels or demographics enter feature extraction."""

import warnings
from itertools import combinations
from pathlib import Path

import numpy as np

from .edf import FS, read_edf
from .features import MARKOV, RHYTHM, SPECTRUM, extract

BINS = ((2, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 40))
LINKS = list(combinations(range(6), 2))
EPS = 1e-12


def summarize(x, axis=0):
    # A missing electrode is imputed *later*, within each training fold only.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanmedian(x, axis=axis)


def log_covariance(z, mask):
    """Log-Euclidean coordinates of a shrinkage covariance on available sensors."""
    ix = np.flatnonzero(mask.any(axis=1))
    # Drop incomplete seconds jointly. Require four clean seconds.
    good = mask[ix].all(0)
    out = np.full((6, 6), np.nan)
    if good.sum() >= 4:
        a = z[ix][:, good].transpose(1, 0, 2)
        c = (a @ a.conj().transpose(0, 2, 1)).real
        tr = np.trace(c, axis1=1, axis2=2)
        c = (c / (tr[:, None, None] + EPS)).mean(0)
        c = 0.95 * c + 0.05 * np.eye(len(ix)) / len(ix)
        w, v = np.linalg.eigh(c)
        out[np.ix_(ix, ix)] = (v * np.log(w)) @ v.T
    return out[np.triu_indices(6)]


def represent(rec):
    basic = extract(rec, True)
    if basic["error"]:
        raise ValueError("Непригодная запись")
    mask = np.array(basic["valid"])
    x = rec.samples
    z = np.fft.rfft((x - x.mean(-1, keepdims=True)) * np.hanning(FS), axis=2)
    ps = abs(z) ** 2
    fine = np.log(ps[:, :, 2:40] + EPS)
    total = ps[:, :, 2:40].sum(2, keepdims=True)
    band = np.stack([ps[:, :, a:b].sum(2) for a, b in BINS], axis=2)
    absolute = np.log(band + EPS)
    rel = absolute - np.log(total + EPS)
    fine -= np.log(total + EPS)
    for arr in (fine, rel, absolute):
        arr[~mask] = np.nan
    center = summarize(rel, 1)
    n = mask.shape[1]
    m = max(1, n // 3)
    dynamics = np.r_[
        summarize(abs(rel - center[:, None, :]), 1).ravel(),
        (summarize(rel[:, -m:], 1) - summarize(rel[:, :m], 1)).ravel(),
        summarize(np.abs(np.diff(rel, axis=1)), 1).ravel(),
    ]
    spectra = summarize(fine, 1)
    curves = np.exp(fine)
    freq = np.arange(2, 40)
    entropy = -(curves * fine).sum(2)
    centroid = (curves * freq).sum(2)
    peak = np.where(mask, curves[:, :, 5:12].argmax(2) + 7, np.nan)
    shape = np.stack([entropy, centroid, peak], axis=-1)
    lateral = center[[0, 1, 2]] - center[[5, 4, 3]]
    measures = []
    cov = []
    i, j = np.array(LINKS).T
    for a, b in BINS:
        zz = z[:, :, a:b]
        cov.extend(log_covariance(zz, mask))
        cross = (zz[i] * zz[j].conj()).sum(-1)
        u = cross / np.sqrt((ps[i, :, a:b].sum(2) + EPS) * (ps[j, :, a:b].sum(2) + EPS))
        clean = mask[i] & mask[j]
        count = clean.sum(1)
        u[~clean] = 0
        # Mean normalized cross-spectrum and weighted phase lag index.
        coh = u.sum(1) / np.maximum(count, 1)
        lag = abs(u.imag.sum(1)) / (abs(u.imag).sum(1) + EPS)
        sync = np.stack([coh.real, abs(coh), lag], axis=1)
        sync[count < 4] = np.nan
        measures.extend(sync.ravel())
    f = basic["features"]
    return {
        "baseline": np.array([f[k] for k in SPECTRUM]),
        "rhythm": np.array([f.get(k, np.nan) for k in RHYTHM]),
        "markov": np.array([f[k] for k in MARKOV]),
        "relative": center.ravel(),
        "absolute": summarize(absolute, 1).ravel(),
        "shape": np.r_[summarize(shape, 1).ravel(), lateral.ravel()],
        "fine": spectra.ravel(),
        "dynamics": dynamics,
        "coupling": np.array(measures),
        "covariance": np.array(cov),
        "time": np.array([float(n)]),
    }


def visit(items):
    if len(items) < 1:
        raise ValueError("Пустой визит")
    values = {k: np.stack([item[k] for item in items]) for k in items[0]}
    typical = {k: summarize(a) for k, a in values.items()}
    if len(items) > 1:
        rel = values["relative"]
        typical["across"] = np.r_[
            summarize(abs(rel - typical["relative"])),
            summarize(rel[-2:]) - summarize(rel[:2]),
        ]
        t = np.log(values["time"][:, 0])
        typical["behavior"] = np.r_[
            np.median(t),
            np.min(t),
            np.max(t),
            np.std(t),
            t[0] - np.median(t[1:]),
            t[-1] - t[0],
            np.median(abs(np.diff(t))),
        ]
    return typical


def dataset(root, pairs):
    out = []
    for person, pair in pairs.items():

        def read(row, person=person):
            return represent(
                read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
            )

        visits = []
        for tasks, quiet in zip(pair["tasks"], pair["rest"]):
            v = visit(
                [read(row) for row in sorted(tasks, key=lambda r: int(r["task"]))]
            )
            if len(quiet) == 1:
                rest = read(quiet[0])
                for name in [
                    "baseline",
                    "relative",
                    "absolute",
                    "fine",
                    "covariance",
                    "coupling",
                    "dynamics",
                ]:
                    v["change_" + name] = v[name] - rest[name]
                    v["rest_" + name] = rest[name]
            visits.append(v)
        out.append(visits)
    keys = sorted({k for pair in out for v in pair for k in v})
    result = {}
    for k in keys:
        example = next(v[k] for pair in out for v in pair if k in v)
        missing = np.full_like(example, np.nan)
        result[k] = np.asarray([[v.get(k, missing) for v in pair] for pair in out])
    return result
