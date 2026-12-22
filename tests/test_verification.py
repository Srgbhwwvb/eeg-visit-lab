import json
from io import BytesIO

import numpy as np
import pytest

from eeglab.app import analyze, demo, webapp
from eeglab.edf import FS, read_edf, synthetic
from eeglab.phase import inspect_phase, ppc
from eeglab.reference import read_labels, train_reference
from eeglab.short import evaluate, fixed_features
from eeglab.symptoms import evaluate_caps
from eeglab.verification import matched_times, order, phase_summary


def test_phase_keeps_original_block_times():
    t = np.arange(48 * FS) / FS
    x = np.tile(np.sin(2 * np.pi * 1.875 * t + 0.63), (6, 1)).reshape(6, 48, FS)
    good = np.ones((6, 48), bool)
    good[:, 8:12] = False
    z, count = ppc(x, good)
    assert np.all(count == 11)
    assert np.all(z[:, 0, 0] > 0.999)
    assert np.all(z[:, 0, 1] < 0.05)
    assert inspect_phase(x, good)[0]["contrast"] < 0
    assert inspect_phase(x[:, :15], good[:, :15]) == []
    assert inspect_phase(x, np.zeros_like(good)) == []


def test_locked_vs_random_and_am():
    rng = np.random.default_rng(42)
    t = np.arange(80 * FS) / FS
    x = np.sin(2 * np.pi * 2 * t) + (1 + 0.9 * np.cos(2 * np.pi * 0.25 * t)) * np.sin(
        2 * np.pi * 12 * t
    )
    good = np.ones((6, 80), bool)
    arr = np.tile(x, (6, 1)).reshape(6, 80, FS)
    rows = inspect_phase(arr, good)
    assert rows[0]["center"] > 0.99
    assert rows[4]["center"] > 0.99
    noise = inspect_phase(rng.normal(size=arr.shape), good)
    assert abs(noise[0]["center"]) < 0.1
    assert phase_summary(np.tile(ppc(arr, good)[0], (3, 2, 1, 1, 1)))["2 Гц"]["n"] == 3


def test_fixed_crop_and_model():
    rec = read_edf(synthetic(damage=False))
    expected = fixed_features(rec)
    rec.samples[:, 20:] = 0
    np.testing.assert_array_equal(expected, fixed_features(rec))
    assert fixed_features(read_edf(synthetic(seconds=19))) is None
    data = [
        [[(1, expected + i)], [(2, expected + i + 0.1), (3, expected + i + 0.2)]]
        for i in range(10)
    ]
    report, params = evaluate(data)
    assert report["records"] == 30 and report["people"] == 10
    result = analyze(demo("single"), None, "single", extras={"short": params})
    assert result["predictions"][0]["key"] == "single"
    assert not analyze(demo("reference"), None, "reference", extras={"short": params})[
        "predictions"
    ]


def test_match_common_timing_and_reverse():
    a = matched_times([(1, 10, 40), (2, 60, 30), (4, 160, 20)])
    b = matched_times([(1, 0, 20), (2, 25, 15), (3, 75, 60)])
    ab = order(a, b)
    assert ab["tasks"] == 2 and ab["pauses"] == 1 and ab["label"] == "B позже"
    assert ab["ratio"] == pytest.approx(2)
    assert ab["score"] == pytest.approx(-order(b, a)["score"])
    assert order(a, a)["label"] == "Ничья"
    assert order(a, matched_times([(3, 50, 45)])) is None
    with pytest.raises(ValueError):
        matched_times([(2, 1, 1), (2, 3, 1)])


def test_web_numbers_and_missing_reference():
    c = webapp(None).test_client()
    headers = {"X-EEG-Lab": "local"}
    data = {"mode": "pair"}
    for k, g in zip("ab", demo("pair")):
        data[k] = [(BytesIO(x), "signal.edf") for x in g[::-1]]
        data[k + "_number"] = list("54321")
    r = c.post("/analyze", data=data, headers=headers)
    assert (
        r.status_code == 200 and r.json["additional"]["matched"]["label"] == "B позже"
    )
    assert r.json["records"][0]["phase"]
    r = c.post("/analyze", data={"demo": 1, "mode": "reference"}, headers=headers)
    assert not r.json["predictions"] and "не определён" in r.json["message"]
    with pytest.raises(ValueError, match="Повтор номера"):
        analyze(demo("visit"), None, numbers=[[1, 2, 3, 4, 4]])


def test_only_independent_case_control(tmp_path):
    header = "participant,recording,reference\n"
    rows = []
    for i in range(12):
        (tmp_path / f"{i}.edf").write_bytes(synthetic(i, 24, False))
        rows.append(f"person{i},{i}.edf,{'case' if i % 2 else 'control'}\n")
    file = tmp_path / "labels.csv"
    file.write_text(header + "".join(rows))
    results = train_reference(file, tmp_path)
    assert results["cases"] == results["controls"] == 6
    model = json.loads((tmp_path / "reference.json").read_text())
    output = analyze(demo("reference"), None, "reference", extras={"reference": model})
    assert output["predictions"][0]["key"] == "reference"
    for line in [
        "new,1.edf,До\n",
        "person0,2.edf,case\n",
        "new,2.edf,control\n",
        "new,../outside,case\n",
    ]:
        file.write_text(header + "".join(rows) + line)
        with pytest.raises(ValueError):
            read_labels(file)


def test_caps_quartiles_are_training_only():
    rng = np.random.default_rng(22)
    blocks = {
        k: rng.normal(size=(24, 2, 5))
        for k in ("baseline", "shape", "absolute", "phase", "behavior", "pauses")
    }
    labels = {i: (None, 50 + i, 48 + i) for i in range(24)}
    a = evaluate_caps(blocks, list(labels), labels)
    assert a["lower"] == 24 and a["omitted"] + a["low"] + a["high"] == 48
    from eeglab.study import folds

    for i, (_, te) in enumerate(folds(24)):
        changed = labels.copy()
        for j in te:
            changed[j] = (None, 330, 330)
        assert (
            evaluate_caps(blocks, list(labels), changed)["cutoffs"][i]
            == a["cutoffs"][i]
        )


def test_replay_excludes_known_copies_and_mixed_people():
    raw = demo("visit")[0]
    digests = [read_edf(b).digest for b in raw]
    replay = {
        "blocked": {digests[0]: "Точная копия"},
        "lookup": {d: [int(i == 4), 0, i + 1] for i, d in enumerate(digests)},
        "assignments": [{"main": 0}, {"main": 0}],
        "fits": {"main": [{}]},
    }
    a = analyze([raw[:4]], None, extras={"replay": replay})
    assert a["heldout"] and a["records"][0]["error"] == "Точная копия"
    dup = analyze([[raw[0], *raw[:4]]], None, extras={"replay": replay})
    assert dup["heldout"] and sum(bool(r["error"]) for r in dup["records"]) == 2
    with pytest.raises(ValueError, match="разных участников"):
        analyze([raw], None, extras={"replay": replay})
    with pytest.raises(ValueError, match="Номер файла"):
        analyze([raw[1:4]], None, extras={"replay": replay}, numbers=[[1, 2, 3]])
    assert not analyze([[raw[0]]], None, "qc", extras={"replay": replay})["records"][0][
        "error"
    ]


def test_tail_bootstrap_with_complete_separation():
    from eeglab.symptoms import _tail_ci

    targets = np.array([[1, -1], [1, 0], [0, -1]])
    samples = np.array([[0, 1, 2], [0, 0, 0], [1, 1, 1]])
    assert _tail_ci(targets, targets, samples) == [1, 1]
    assert _tail_ci(targets, targets * 0, samples) == [0.5, 0.5]
