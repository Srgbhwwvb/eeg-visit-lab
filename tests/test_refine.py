from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from eeglab.edf import read_edf, synthetic
from eeglab.neural import segments
from eeglab.refine import (
    EDGE,
    SIZES,
    affine_mean,
    covariances,
    geometry,
    inner_winners,
    paired_null,
    perturbations,
    shortlist,
    study_fold,
    tangent,
)
from eeglab.study import auc, folds


def blocks():
    rng = np.random.default_rng(333)
    d = {
        k: rng.normal(size=(28, 2, m))
        for k, m in [
            (EDGE, 96),
            ("pauses", 3),
            ("behavior", 7),
            ("baseline", 12),
            ("temporal", 96),
        ]
    }
    d[EDGE][:, 1, [42, 94]] += 6
    return d


def test_train_rank_and_test_independence():
    b = blocks()
    tr, te = folds(28)[0]
    with threadpool_limits(1):
        a, ix = shortlist(b, tr, te)
        assert set(ix) == {42, 94}
        assert not any((0 <= i % 48 - 40 < 8) for i in shortlist(b, tr, te, drop=5)[1])
        choices = inner_winners(b, tr, 177)
        for v in b.values():
            v[te, 1] = 1000
        z, ix2 = shortlist(b, tr, te)
        assert choices == inner_winners(b, tr, 177)
        np.testing.assert_array_equal(ix, ix2)
        for k in a:
            np.testing.assert_allclose(a[k][:, 0], z[k][:, 0])
        with pytest.raises(ValueError, match="Пересечение"):
            shortlist(b, tr, tr)


def test_caps_not_used_at_prediction():
    b = blocks()
    tr, te = folds(28)[1]
    y = np.arange(28, dtype=float)
    with threadpool_limits(1):
        x = study_fold(b, tr, te, 19, responders=y, nested=False)[0]
        y[te] = np.nan
        z = study_fold(b, tr, te, 19, responders=y, nested=False)[0]
    for k in x:
        np.testing.assert_allclose(x[k], z[k])


def test_nested_null_refits_all_feature_counts():
    b = blocks()

    def direct(t):
        preds = {f"eeg{k}": np.zeros((28, 2)) for k in SIZES}
        for tr, te in folds(28):
            s, _ = shortlist(t, tr, te)
            for k, v in preds.items():
                v[te] = s[k]
        return {k: float(auc(v)) for k, v in preds.items()}

    with threadpool_limits(1):
        res = paired_null(b[EDGE], reps=9)
        actual = direct(b)
        for k in actual:
            assert res[k]["auc"] == pytest.approx(actual[k])
            assert 0 < res[k]["raw_p"] <= res[k]["max_p"] <= 1
        from eeglab.study import SEED

        signals = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(10, 28))
        null = []
        for signs in signals[1:]:
            alt = b[EDGE].copy()
            alt[signs < 0] = alt[signs < 0, ::-1]
            null.append(max(direct({**b, EDGE: alt}).values()))
        for k in actual:
            assert res[k]["max_p"] == pytest.approx(
                (1 + sum(x >= actual[k] for x in null)) / 10
            )


def test_spd_and_neural_preprocessing():
    rec = read_edf(synthetic(seconds=51, damage=True))
    c = covariances(rec)
    assert c.shape == (2, 6, 6, 6)
    assert np.linalg.eigvalsh(c).min() > 0
    np.testing.assert_allclose(tangent(c, c), 0, atol=1e-8)
    np.testing.assert_allclose(
        affine_mean(np.stack([c, 4 * c])), 2 * c, rtol=1e-6, atol=1e-4
    )
    z = segments(rec)
    assert z.shape == (5, 2, 6, 500)
    assert np.isfinite(z).all() and np.max(np.abs(z)) <= 6.0
    tiny = replace(rec, samples=rec.samples[:, :19], clipped=rec.clipped[:, :19])
    with pytest.raises(ValueError):
        segments(tiny)
    with pytest.raises(ValueError):
        covariances(tiny)


def test_geometry_uses_training_center():
    rng = np.random.default_rng(222)
    t = rng.normal(size=(8, 2, 2, 6, 6, 6))
    t = t @ t.swapaxes(-1, -2) + np.eye(6)
    tr = np.arange(6)
    a = geometry(t, tr)
    t[6:] *= 30
    b = geometry(t, tr)
    for k in a:
        np.testing.assert_allclose(a[k][tr], b[k][tr])


def test_window_perturbations():
    rec = read_edf(synthetic(seconds=60, damage=False))
    vals = perturbations(rec)
    assert set(vals) == {"trim_one", "w18", "w22", "filtered"}
    assert all(v.shape == (96,) and np.isfinite(v).all() for v in vals.values())
