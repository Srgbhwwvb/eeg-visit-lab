"""Synthetic checks of patient isolation, fit algebra and selective predictions."""

import numpy as np
import pytest
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

from eeglab.edf import FS, Recording
from eeglab.priority import (
    CHANNEL,
    adaptive,
    candidate,
    caps_weights,
    coverage,
    design,
    edge,
    gate,
    inputs,
    loss,
    predict_pool,
    randomization,
    run_folds,
    split,
)


def tiny():
    rng = np.random.default_rng(991)
    shape = (16, 2, 5, 2)
    raw = rng.normal(size=(*shape, 96))
    raw[:, 1, :, :, 46] += 0.9
    timing = np.zeros(shape)
    timing[..., 0] = np.arange(5) * 90 + rng.integers(0, 5, size=shape[:-1])
    timing[..., 1] = rng.integers(30, 60, size=shape[:-1])
    return {
        "raw": raw,
        "low": raw * 0.8,
        "high": raw * 0.5,
        "wide": raw * 0.9,
        "present": np.ones(shape[:-1], bool),
        "quality": rng.uniform(0.8, 1, size=(*shape, 6)),
        "bands": rng.normal(size=(*shape, 6, 9)),
        "timing": timing,
    }


def test_weight_scale_and_ties():
    np.testing.assert_allclose(
        caps_weights(np.array([1.0, np.nan, 2.0, 2.0, 3.0])), [0.5, 1, 1, 1, 1.5]
    )
    np.testing.assert_allclose(caps_weights(np.array([np.nan, 4.0])), 1)
    np.testing.assert_allclose(caps_weights(np.array([3.0, 3.0, 3.0])), 1)


def test_joint_gradient():
    rng = np.random.default_rng(8)
    a = rng.normal(size=(8, 5))
    args = (
        a.T @ a,
        rng.normal(size=5),
        a[1::2] - a[::2],
        np.array([0.5, 0.9, 1.1, 1.5]),
    )
    assert (
        check_grad(
            lambda w: loss(w, *args)[0], lambda w: loss(w, *args)[1], np.ones(5) * 0.12
        )
        < 1e-5
    )


def test_filter_and_artifact_mask():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(6, 20, FS))
    x[5] = 0
    rec = Recording(x, np.zeros_like(x, bool), "", "", 0, False, 1.0)
    z = edge(rec, slice(0, 20))
    for k in ("raw", "low", "wide", "high"):
        assert np.isnan(z[k][CHANNEL == 5]).all()
        assert np.isfinite(z[k][CHANNEL != 5]).all()
    assert z["quality"][5] == 0


def test_first_three_cannot_use_later_timing_or_signal():
    a = tiny()
    x = design(a, 3)
    a["timing"][:, :, 3:] *= 2
    a["raw"][:, :, 3:] += 100
    y = design(a, 3)
    for k in ("delta", "level", "pauses", "behavior", "present"):
        np.testing.assert_allclose(x[k], y[k], equal_nan=True)


def test_prediction_independent_of_other_test_visit_and_heldout_caps():
    a = tiny()
    tr, te = np.arange(12), np.arange(12, 16)
    d = np.arange(16, dtype=float)
    with threadpool_limits(1):
        orig = inputs(a)
        y, chosen, m = split(orig, tr, te, d, 5)
        np.testing.assert_allclose(
            y["reference"], predict_pool(orig[0], tr, te), atol=1e-10
        )
        d[te] = np.nan
        for k in ["raw", "low", "high", "wide", "timing", "bands", "quality"]:
            a[k][te, 1] = 0 if k != "timing" else 45
        z, key, n = split(inputs(a), tr, te, d, 5)
        assert key == chosen
        np.testing.assert_array_equal(m[:, :, 0], n[:, :, 0])
        for k in y:
            np.testing.assert_allclose(y[k][:, 0], z[k][:, 0], atol=1e-10)
        with pytest.raises(ValueError):
            candidate(orig, tr, tr, d)


def test_gate_and_counts():
    z = np.array([[-0.1, 0.8], [0.9, -0.15]])
    threshold = gate(np.array([-0.1, 0.2, -0.4, 0.8]), z, 0.5)
    np.testing.assert_array_equal(threshold, [[False, True], [True, False]])
    stats = coverage(z, np.stack([gate(z, z, 0), threshold]))
    assert stats["0"]["n"] == 4
    assert stats["10"]["n"] == 2 and stats["10"]["correct"] == 1
    assert stats["10"]["before"] == stats["10"]["after"] == 1
    with pytest.raises(ValueError):
        gate(z, z, 1.1)


def test_crossfit_and_placebo_with_constant_caps():
    raw = tiny()
    x = inputs(raw)
    d = np.ones(16)
    from eeglab.study import SEED

    with threadpool_limits(1):
        y, counts, m = run_folds(x, d, SEED)
        assert sum(counts.values()) == 5 and m[0].all()
        assert (np.diff(m.astype(int), axis=0) <= 0).all()
        np.testing.assert_allclose(y["reference"], y["caps"])
        assert randomization(x, d, y, 3)["at_least_observed"] == 3
        r = adaptive(x, SEED)
        assert np.isclose((r["adaptive"] - r["three"]) * 32, r["fixed"] - r["lost"])
        assert 3 <= r["mean_tasks"] <= 5
