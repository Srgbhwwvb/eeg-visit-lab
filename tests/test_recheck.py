from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from eeglab.edf import read_edf, synthetic
from eeglab.recheck import (
    OTHER,
    PRIMARY,
    clinical,
    clinical_design,
    disjoint_features,
    features,
    fit_visits,
    pattern_entropy,
    permutation_family,
    spatial,
    temporal_fold,
)
from eeglab.study import auc, folds


def test_only_edges_are_used():
    rec = read_edf(synthetic(seconds=60, damage=False))
    mod = replace(rec, samples=rec.samples.copy())
    mod.samples[:, 20:40] *= 100
    a, b = features(rec), features(mod)
    for k in a:
        np.testing.assert_allclose(a[k], b[k])
    with pytest.raises(ValueError):
        features(read_edf(synthetic(seconds=19)))


def test_disjoint_difference_changes_sign():
    rec = read_edf(synthetic(seconds=48, damage=False))
    # Swap the first and last 10 s without reversing the samples in any second.
    ix = np.r_[38:48, 10:38, 0:10]
    flip = replace(rec, samples=rec.samples[:, ix], clipped=rec.clipped[:, ix])
    a, b = disjoint_features(rec), disjoint_features(flip)
    for k in ("disjoint", "bandpass", "disjoint_qc"):
        np.testing.assert_allclose(a[k], -b[k])


def test_spatial_and_entropy():
    r = read_edf(synthetic(seconds=40, damage=False))
    mask = np.ones((6, 40), bool)
    z = spatial(r.samples, mask)
    np.testing.assert_allclose(z[:6].sum(), 1)
    np.testing.assert_allclose(z[12:].reshape(6, 6).sum(1), 1)
    mask[0] = False
    assert np.isnan(spatial(r.samples, mask)).all()
    assert abs(pattern_entropy(np.arange(100)[None, None, :], 2).item()) < 1.0e-8
    assert pattern_entropy(r.samples, 1).max() <= 1


def test_training_only_and_separation():
    rng = np.random.default_rng(59)
    x = {"spec": rng.normal(size=(25, 2, 6))}
    before = rng.normal(size=25)
    tr, te = folds(25)[0]
    a = clinical_design(x, before, tr, te)
    x["spec"][te] += 100
    before[te] += 20
    b = clinical_design(x, before, tr, te)
    for k in a:
        np.testing.assert_allclose(a[k][0], b[k][0])
    with pytest.raises(ValueError, match="Пересечение"):
        fit_visits(x, tr, tr)


def test_permutations_refit_same_model():
    rng = np.random.default_rng(205)
    names = (
        PRIMARY
        + OTHER
        + (
            "disjoint",
            "early_control",
            "bandpass",
            "disjoint_qc",
            "baseline",
            "behavior",
            "shape",
            "absolute",
            "pauses",
        )
    )
    x = {k: rng.normal(size=(24, 2, 4)) for k in names}
    with threadpool_limits(1):
        ref = permutation_family(x, 19)
        scores = np.zeros((24, 2))
        for tr, te in folds(24):
            scores[te] = temporal_fold(x, tr, te)["disjoint"]
    assert ref["disjoint"]["auc"] == pytest.approx(auc(scores))
    assert all(0 < r["raw_p"] <= r["max_p"] <= 1 for r in ref.values())


def test_no_events_no_clinical_claim():
    with pytest.raises(ValueError, match="Меньше пяти"):
        clinical({}, np.ones((40, 2)))
