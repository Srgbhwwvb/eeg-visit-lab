"""Within-record phase consistency. No assumed position of the first click."""

import numpy as np

from .edf import FS

FREQUENCIES = (2.0, 4.0, 6.0, 8.0, 0.25, 2.0)
LABELS = ("2 Гц", "4 Гц", "6 Гц", "8 Гц", "Огибающая · 0,25 Гц", "Огибающая · 2 Гц")
CENTERS = np.asarray(FREQUENCIES)[:, None] + np.array([-0.125, 0, 0.125])
BLOCK = 4


def ppc(x, valid):
    """Output [electrode, frequency, left/center/right] and clean block counts.

    Phase is referenced to the original sample indices even across rejected blocks.
    Pairwise phase consistency excludes self-pairs. The side bins are correlated
    with the center under tapering and zero padding, hence the paired comparison.
    """
    n = x.shape[1] // BLOCK
    if n < 4:
        return np.full((len(x), len(FREQUENCIES), 3), np.nan), np.zeros(len(x), int)
    good = valid[:, : n * BLOCK].reshape(len(x), n, BLOCK).all(-1)
    w = x[:, : n * BLOCK].reshape(len(x), n, FS * BLOCK)
    freq = np.fft.rfftfreq(FS * BLOCK, 1 / FS)
    carrier = np.fft.irfft(np.fft.rfft(w) * ((freq >= 8) & (freq < 30)), axis=-1)

    def spectrum(z, grid):
        tapered = (z - z.mean(-1, keepdims=True)) * np.hanning(FS * BLOCK)
        return np.fft.rfft(tapered, n=2 * BLOCK * FS)[
            ..., np.rint(grid * 2 * BLOCK).astype(int)
        ]

    z = np.concatenate(
        [spectrum(w, CENTERS[:4]), spectrum(carrier**2, CENTERS[4:])], axis=2
    )
    positions = np.arange(n)[:, None, None] * BLOCK
    z *= np.exp(-2j * np.pi * positions * CENTERS)
    use = good[:, :, None, None] & (np.abs(z) > 1e-10)
    unit = np.divide(z, abs(z), out=np.zeros_like(z), where=use)
    k = use.sum(1)
    val = (abs(unit.sum(1)) ** 2 - k) / np.maximum(1, k * (k - 1))
    val[k < 4] = np.nan
    return val, good.sum(1)


def means(a, axis=0):
    count = np.isfinite(a).sum(axis=axis)
    return np.where(count > 0, np.nansum(a, axis=axis) / np.maximum(1, count), np.nan)


def inspect_phase(x, valid):
    values, counts = ppc(x, valid)
    rows = []
    for name, grid, v in zip(LABELS, CENTERS, values.transpose(1, 0, 2)):
        usable = np.isfinite(v).all(-1)
        if usable.sum() < 3:
            continue
        left, center, right = v[usable].mean(0)
        rows.append(
            {
                "name": name,
                "hz": grid.tolist(),
                "left": float(left),
                "center": float(center),
                "right": float(right),
                "contrast": float(center - (left + right) / 2),
                "channels": int(usable.sum()),
                "blocks": int(min(counts[usable])),
            }
        )
    return rows
