"""Signal features. No file names, dates, subject identifiers or visit labels here."""

import numpy as np

from .edf import CHANNELS, FS, Recording

BANDS = {
    "θ 4–7 Гц": (4, 8),
    "α 8–12 Гц": (8, 13),
    "β 13–29 Гц": (13, 30),
    "30–39 Гц": (30, 40),
}
ZONES = {"затылок": (0, 5), "виски": (1, 4), "лоб": (2, 3)}
STATES = ("β", "≈", "α")
SPECTRUM = [f"{zone} · {band}" for zone in ZONES for band in BANDS]
MARKOV = [f"{a} → {b}" for a in STATES for b in STATES]
RHYTHM = ["ритм 2 Гц", "модуляция 2 Гц", "модуляция 0,25 Гц"]
QUALITY = ["доля брака", "нестабильность каналов", "доля насыщения"]
DURATION = ["время решения, с"]
EPS = 1e-12


def transition_matrix(states, valid):
    """Estimate P(next | current) with 1/2 pseudocount per cell. Never bridge gaps."""
    ok = valid[:, :-1] & valid[:, 1:]
    pairs = 3 * states[:, :-1][ok] + states[:, 1:][ok]
    counts = np.bincount(pairs, minlength=9).reshape(3, 3) + 0.5
    return counts / counts.sum(axis=1, keepdims=True)


def rhythm(x, valid):
    # No phase synchronization assumed. Compare 8 s bins with local neighbours.
    if x.shape[1] < 8:
        return None
    good = np.lib.stride_tricks.sliding_window_view(valid, 8, axis=1)[:, ::4].all(-1)
    if not good.any():
        return None
    windows = np.lib.stride_tricks.sliding_window_view(x, 8, axis=1)[:, ::4][good]
    windows = windows.transpose(0, 2, 1).reshape(-1, 8 * FS)
    fft = np.fft.rfft(windows, axis=1)
    freq = np.fft.rfftfreq(8 * FS, 1 / FS)
    carrier = np.fft.irfft(fft * ((freq >= 8) & (freq < 30)), axis=1)

    def power(y):
        return (
            abs(
                np.fft.rfft((y - y.mean(1, keepdims=True)) * np.hanning(8 * FS), axis=1)
            )
            ** 2
        )

    def contrast(p, i):
        return float(
            np.median(
                10
                * np.log10((p[:, i] + EPS) / (0.5 * (p[:, i - 1] + p[:, i + 1]) + EPS))
            )
        )

    env = power(carrier**2)
    return [contrast(power(windows), 16), contrast(env, 16), contrast(env, 2)]


def extract(rec: Recording, preview=False):
    x = rec.samples
    n = x.shape[1]
    diff = np.diff(x, axis=2)
    z = x - x.mean(-1, keepdims=True)
    power = abs(np.fft.rfft(z * np.hanning(FS), axis=2)) ** 2
    flags = {
        "плоская линия": (x.std(2) < 0.3) | ((diff == 0).mean(2) > 0.9),
        "насыщение": rec.clipped.any(2),
        "скачок": np.max(abs(diff), axis=2) > 100,
        "размах": np.ptp(x, axis=2) > 300,
        "ВЧ-шум": power[:, :, 40:56].sum(2) > 0.45 * (power[:, :, 2:].sum(2) + EPS),
    }
    valid = ~np.logical_or.reduce(list(flags.values()))
    usable = valid.sum(1) >= max(8, n * 0.5)
    valid[~usable] = False
    qc = []
    for i, c in enumerate(CHANNELS):
        qc.append(
            {
                "channel": c,
                "used": bool(usable[i]),
                "bad": int(np.logical_or.reduce([f[i] for f in flags.values()]).sum()),
                "reasons": {k: int(f[i].sum()) for k, f in flags.items() if f[i].any()},
            }
        )
    result = {"seconds": n, "qc": qc, "features": {}, "error": None}
    if preview:
        # Spectral density in dB re 1 µV²/Hz, from 2 to 40 Hz.
        result["heat"] = np.round(
            10
            * np.log10(
                EPS + power[:, :, 2:41] * 2 / (FS * np.sum(np.hanning(FS) ** 2))
            ),
            1,
        ).tolist()
        result["valid"] = valid.tolist()
    if (
        n < 12
        or usable.sum() < 4
        or any(not usable[list(idx)].any() for idx in ZONES.values())
    ):
        result["error"] = (
            "Нужно ≥12 с, ≥4 пригодных каналов и хотя бы один в каждой зоне."
        )
        return result
    bands = np.stack([power[:, :, a:b].sum(2) for a, b in BANDS.values()], axis=2)
    rel = 10 * np.log10((bands + EPS) / (bands.sum(2, keepdims=True) + 4 * EPS))
    f = result["features"]
    for zone, idx in ZONES.items():
        typical = np.median(
            [np.median(rel[i, valid[i]], axis=0) for i in idx if usable[i]], axis=0
        )
        f.update({f"{zone} · {name}": float(v) for name, v in zip(BANDS, typical)})
    ab = 10 * np.log10((bands[:, :, 1] / 5 + EPS) / (bands[:, :, 2] / 17 + EPS))
    states = np.digitize(ab, [-3, 3])
    f.update(zip(MARKOV, map(float, transition_matrix(states, valid).ravel())))
    proxy = rhythm(x, valid)
    if proxy is not None:
        f.update(zip(RHYTHM, proxy))
    f.update(
        zip(
            QUALITY,
            [
                float(1 - valid.mean()),
                float(valid.mean(1).std()),
                float(rec.clipped.mean()),
            ],
        )
    )
    f[DURATION[0]] = n
    return result


def aggregate(features, names):
    """One feature vector per visit, equal weight for each available table."""
    rows = [
        [row[name] for name in names]
        for row in features
        if all(name in row for name in names)
    ]
    if not rows:
        raise ValueError("Нет пригодных записей.")
    return np.median(rows, axis=0)
