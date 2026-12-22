import numpy as np

from eeglab.features import SPECTRUM
from eeglab.longitudinal import change_predictions, evaluate_change, stability
from eeglab.study import folds


def sample():
    rng = np.random.default_rng(42)
    x = {
        name: rng.normal(size=(24, 2, 4))
        for name in ("baseline", "shape", "behavior", "pauses")
    }
    y = rng.integers(30, 90, size=(24, 2))
    return x, y


def test_heldout_caps_do_not_affect_predictions():
    x, y = sample()
    ref = change_predictions(x, y)
    _, te = folds(len(y))[0]
    y[te, 1] += 120
    new = change_predictions(x, y)
    for k in ref:
        np.testing.assert_allclose(ref[k][te], new[k][te])


def test_constant_drop_no_increase_detected():
    x, y = sample()
    y[:, 1] = y[:, 0] - 11
    result = evaluate_change(x, y)
    assert result["unchanged"]["mae"] == 11
    assert result["baseline"]["mae"] == 0 and result["baseline"]["rho"] is None
    assert result["median"]["correct_decrease"] == len(y)


def test_disjoint_tables_and_excluded_incomplete_subject():
    pairs = {}
    for i in range(16):
        visits = []
        for j in (0, 1):
            visits.append(
                [
                    {"task": str(k), "features": dict.fromkeys(SPECTRUM, 0.5 * i + j)}
                    for k in range(1, 6)
                ]
            )
        pairs[str(i)] = {"tasks": visits}
    pairs["0"]["tasks"][1].pop()
    s = stability(pairs)
    assert s["n"] == 15 and s["same_direction"] == 15 and s["median_within_gap"] == 0
