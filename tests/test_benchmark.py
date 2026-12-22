import numpy as np
import pytest

from eeglab.benchmark import nested_fold, standardized
from eeglab.edf import read_edf, synthetic
from eeglab.extended import represent, visit
from eeglab.followup import (
    evaluate_linear,
    export_linear,
    infer,
    models,
    pause_features,
)


def blocks():
    rng = np.random.default_rng(77)
    data = {
        k: rng.normal(size=(20, 2, d))
        for k, d in [
            ("baseline", 12),
            ("shape", 36),
            ("absolute", 36),
            ("behavior", 7),
            ("pauses", 3),
        ]
    }
    data["shape"][2, 1, :5] = np.nan
    return data


def test_pauses_only_from_adjacent_tasks_and_no_wall_clock():
    a = [(1, 100, 35), (2, 147, 30), (4, 245, 40), (5, 300, 30)]
    np.testing.assert_allclose(np.exp(pause_features(a)), [13.5, 12, 15])
    np.testing.assert_allclose(
        pause_features(a), pause_features([(k, t + 220, d) for k, t, d in reversed(a)])
    )
    assert np.isnan(pause_features([(1, 50, 45), (2, 90, 30), (4, 200, 40)])).all()


def test_features_ignore_dates():
    raw = synthetic()
    a = represent(read_edf(raw))
    b = represent(read_edf(raw[:168] + b"02.04.2513.00.00" + raw[184:]))
    for name in a:
        np.testing.assert_allclose(a[name], b[name])
    assert a["covariance"].shape == (126,) and a["coupling"].shape == (270,)
    assert visit([a, b, a])["behavior"].shape == (7,)


def test_outer_holdout_does_not_change_fitting_or_selection():
    data = blocks()
    tr = np.arange(15)
    te = np.arange(15, 20)
    a, _ = standardized(data["shape"], tr, te)
    _, best = nested_fold(data, ("shape",), tr, te, False, 4)
    data["shape"][te] = 9000
    data["baseline"][te] = -9000
    b, _ = standardized(data["shape"], tr, te)
    _, new = nested_fold(data, ("shape",), tr, te, False, 4)
    np.testing.assert_allclose(a, b)
    assert new == best
    with pytest.raises(ValueError):
        nested_fold(data, ("shape",), tr, tr, True, 42)


@pytest.mark.parametrize("paired", [False, True])
def test_export_matches_heldout_kernel_predictions(paired):
    data = blocks()
    tr = np.arange(16)
    te = np.arange(16, 20)
    ref = models(data, tr, te, paired)
    config = export_linear({k: v[tr] for k, v in data.items()})
    for i, person in enumerate(te):
        visits = [{k: v[person, j] for k, v in data.items()} for j in (0, 1)]
        for j in (0, 1):
            pred = evaluate_linear(
                config, (visits if j == 1 else visits[::-1]) if paired else [visits[j]]
            )
            for name, val in pred.items():
                assert val == pytest.approx(ref[name][i, j], abs=1e-8)


def test_missing_pauses_and_one_or_two_folders(tmp_path):
    cfg = export_linear(blocks())
    folders = []
    for j in range(2):
        folder = tmp_path / str(j)
        folder.mkdir()
        folders.append(folder)
        for i in [1, 3, 5]:
            (folder / str(i)).write_bytes(synthetic(5 * j + i, 24, False))
        assert len(infer([folder], cfg)["результаты"]) == 3
    response = infer(folders, cfg)
    assert not response["достаточно данных о паузах"]
    assert "ЭЭГ и время решения" in response["результаты"]
    with pytest.raises(ValueError, match="Повтор"):
        infer([folder, folder], cfg)
