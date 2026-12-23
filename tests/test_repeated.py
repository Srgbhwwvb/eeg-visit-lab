from itertools import product

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from eeglab.refine import EDGE, shortlist
from eeglab.repeated import (
    add_views,
    chains,
    consistency,
    contrast_loss,
    family,
    fit_hmm,
    fold,
    hmm_features,
    posterior,
    prepare,
    trend,
    view_penalty,
)


def tiny():
    rng = np.random.default_rng(864)
    n = 21
    present = np.ones((n, 2, 5), bool)
    present[::3, :, 2] = False
    delta = rng.normal(size=(n, 2, 5, 96))
    level = rng.normal(size=delta.shape)
    delta[~present] = np.nan
    level[~present] = np.nan
    delta[:, 1, :, 37] += 1.5
    return {
        "delta": delta,
        "level": level,
        "present": present,
        "signals": rng.normal(size=(n, 2, 5, 12, 12)),
        "behavior": rng.normal(size=(n, 2, 7)),
        "pauses": rng.normal(size=(n, 2, 3)),
        "rest_delta": rng.normal(size=(n, 2, 96)),
        "rest_level": rng.normal(size=(n, 2, 96)),
    }


def test_hmm_matches_enumeration():
    a = np.array([[[-1.0], [0.2], [1.5]]])
    x, _, prev, groups = chains(a)
    mu = np.array([[-0.2], [1.2]])
    sigma2 = np.array([[1.1], [0.5]])
    init = np.array([0.6, 0.4])
    trans = np.array([[0.7, 0.3], [0.2, 0.8]])
    gamma, left, right = posterior(x, prev, groups, (mu, sigma2, init, trans))
    ref = np.zeros((3, 2))
    edges = np.zeros((2, 2, 2))
    emit = np.exp(-0.5 * (x - mu.T) ** 2 / sigma2.T) / np.sqrt(sigma2.T)
    for i, j, k in product(range(2), repeat=3):
        mass = (
            init[i] * emit[0, i] * trans[i, j] * emit[1, j] * trans[j, k] * emit[2, k]
        )
        ref[np.arange(3), [i, j, k]] += mass
        edges[0, i, j] += mass
        edges[1, j, k] += mass
    np.testing.assert_allclose(gamma, ref / ref.sum(1, keepdims=True))
    np.testing.assert_allclose(
        left[:, :, None] * trans * right[:, None, :],
        edges / edges.sum((1, 2), keepdims=True),
    )


def test_hmm_never_joins_artifacts_or_tasks():
    z = np.random.default_rng(44).normal(size=(3, 20, 3))
    z[0, 6] = np.nan
    z[1] = np.nan
    _, _, prev, levels = chains(z)
    assert np.sum(prev < 0) == 3
    assert sum(map(len, levels)) == 36
    fit = fit_hmm(z, iterations=4)
    h = hmm_features(z, fit)
    assert np.isnan(h[1]).all()
    np.testing.assert_allclose(h[[0, 2], :3].sum(1), 1)
    np.testing.assert_allclose(h[[0, 2], 6:].reshape(-1, 3).sum(1), 1)
    z[2] *= 100
    np.testing.assert_allclose(hmm_features(z, fit)[0], h[0])


def test_contrastive_gradient_and_mask():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(3, 2, 5, 6))
    mask = np.ones((3, 2, 5), bool)
    mask[0, 0, 2] = False
    w = rng.normal(size=24)
    f, g = contrast_loss(w, x, mask)
    dirn = rng.normal(size=24)
    eps = 1.0e-6
    numerical = (
        contrast_loss(w + eps * dirn, x, mask)[0]
        - contrast_loss(w - eps * dirn, x, mask)[0]
    ) / (2 * eps)
    assert g @ dirn == pytest.approx(numerical, abs=1.0e-6)
    x[~mask] *= 100
    assert f == pytest.approx(contrast_loss(w, x, mask)[0])
    assert f == pytest.approx(contrast_loss(w, x[:, ::-1], mask[:, ::-1])[0])


def test_table_index_preserves_missing_tasks():
    y = np.arange(1.0, 6.0)[None, None, :, None] * 3 + 11
    y[:, :, 1:3] = np.nan
    assert trend(y).item() == pytest.approx(3.0)
    y[:, :, 3:] = np.nan
    assert np.isnan(trend(y)).all()


def test_classification_is_per_visit_and_fold_fitted():
    raw = tiny()
    tr, te = np.arange(16), np.arange(16, 21)
    with threadpool_limits(1):
        z = add_views(prepare(raw))
        a, views = fold(z, tr, te, 779, rest=True)
        for t in raw.values():
            if t.dtype.kind == "f":
                t[te, 1] = t[te, 1] * 0.03 + 99
        b, v = fold(add_views(prepare(raw)), tr, te, 779, rest=True)
        for k, r in a.items():
            np.testing.assert_allclose(b[k][:, 0], r[:, 0], atol=1.0e-9)
        for k, r in views.items():
            np.testing.assert_allclose(v[k][:, 0], r[:, 0], atol=1.0e-9)
        with pytest.raises(ValueError, match="Пересечение"):
            fold(z, tr, tr, 779)


def test_reproduces_preceding_comparator():
    z = add_views(prepare(tiny()))
    tr, te = np.arange(16), np.arange(16, 21)
    with threadpool_limits(1):
        previous, _ = shortlist({**z, EDGE: z["visit"]}, tr, te)
        a, t = family(z, tr, te)
    np.testing.assert_allclose(a["base2"][:, :, 0], previous["eeg2"])
    np.testing.assert_allclose((a["base2"][:, :, 0] + t) / 2, previous["combined2"])


def test_masked_penalty_and_split_summary():
    z = np.ones((1, 2, 5, 2))
    mask = np.ones((1, 2, 5), bool)
    mask[0, 0, 2] = False
    z[0, 0, 2] = 80
    np.testing.assert_allclose(view_penalty(z, mask, np.ones((1, 2, 2))), 0)
    v = consistency(np.array([[[-2.0, -1.0], [2.0, 1.0]], [[1.0, -1.0], [2.0, 3.0]]]))
    assert v["visits"] == 4 and v["different"] == 1 and v["direction_same"] == 2
