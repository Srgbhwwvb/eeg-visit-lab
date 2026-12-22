from io import BytesIO

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from eeglab.app import analyze, demo, score, webapp
from eeglab.cohort import VISITS, clean, scan
from eeglab.edf import FS, read_edf, synthetic
from eeglab.features import MARKOV, SPECTRUM, extract, rhythm, transition_matrix
from eeglab.study import auc, differences, export, folds, predict, run, train


def test_edf_and_unfinished_length():
    raw = synthetic()
    rec = read_edf(raw)
    assert rec.samples.shape == (6, 48, 125)
    assert rec.events == 0 and not rec.unknown_length
    assert np.max(abs(rec.samples[2, 3:12])) < 0.04
    unfinished = read_edf(raw[:236] + b"-1      " + raw[244:])
    assert unfinished.unknown_length and unfinished.digest == rec.digest
    assert read_edf(raw[:168] + b"02.03.26" + raw[176:]).digest == rec.digest


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"wrong",
        synthetic()[:-1],
        synthetic()[:-1614],
        synthetic().replace(b"O1 ", b"X1 ", 1),
    ],
)
def test_bad_files(bad):
    with pytest.raises(ValueError):
        read_edf(bad)


def test_faults_and_spectral_peak():
    r = extract(read_edf(synthetic()), True)
    assert r["qc"][2]["reasons"] == {"плоская линия": 9}
    assert r["qc"][4]["reasons"]["скачок"] == 3
    assert sum(r["valid"][2]) == 39
    assert np.argmax(np.median(r["heat"][0], axis=0)) + 2 == 10
    assert set(SPECTRUM + MARKOV) <= r["features"].keys()


def test_lost_region_and_short():
    rec = read_edf(synthetic())
    rec.samples[[0, 5]] = 0
    assert extract(rec)["error"]
    assert extract(read_edf(synthetic(seconds=10)))["error"]


def test_artefacts():
    rec = read_edf(synthetic(damage=False))
    rec.clipped[0, 0, 0] = True
    rec.samples[1, 3] = 20 * np.sin(2 * np.pi * 50 * np.arange(FS) / FS)
    qc = extract(rec)["qc"]
    assert qc[0]["reasons"]["насыщение"] == 1
    assert qc[1]["reasons"]["ВЧ-шум"] == 1


def test_markov_ignores_gap_and_channel_boundaries():
    states = np.array([[0, 1, 2, 2], [0, 2, 0, 1]])
    valid = np.array([[True, False, True, True], [True, True, True, False]])
    p = transition_matrix(states, valid)
    np.testing.assert_allclose(
        p, [[0.2, 0.2, 0.6], [1 / 3] * 3, [1.5 / 3.5, 0.5 / 3.5, 1.5 / 3.5]]
    )
    np.testing.assert_allclose(p.sum(1), 1)


def test_meter_without_phase():
    t = np.arange(24 * FS) / FS
    x = np.sin(2 * np.pi * 2 * t + 0.47) + (
        1 + 0.7 * np.cos(2 * np.pi * 0.25 * t)
    ) * np.sin(2 * np.pi * 11 * t)
    q = rhythm(x.reshape(1, 24, FS), np.ones((1, 24), bool))
    assert q[0] > 4 and q[2] > 4
    assert rhythm(x.reshape(1, 24, FS), np.zeros((1, 24), bool)) is None


def test_visit_splits():
    all_tests = []
    for tr, te in folds(37):
        assert not set(tr) & set(te)
        all_tests.extend(te)
    assert sorted(all_tests) == list(range(37))


def test_auc_matches_reference_with_ties():
    x = np.array([[0, 0], [1, 1], [0, 1], [-1, 4]])
    assert auc(x) == roc_auc_score(np.tile([0, 1], 4), x.flatten())


def test_serve_math_and_antisymmetry():
    x = np.random.default_rng(42).normal(size=(20, 2, 12))
    d = differences(x)
    model = train(d)
    m = export(model, SPECTRUM)
    expected = predict(model, d)
    assert score(m, d[0, 0])[0] == pytest.approx(expected[0, 0])
    assert score(m, d[0, 0])[0] == pytest.approx(-score(m, d[0, 1])[0])
    logit, terms = score(m, d[0, 1])
    assert sum(t["value"] for t in terms) + m["bias"] == pytest.approx(logit)


def test_duplicate_exclusion_and_dates():
    rows = [
        {
            "person": p,
            "visit": v,
            "name": str(k),
            "task": str(k),
            "error": None,
            "date": "2026-01-0" + str(i + 1),
            "digest": f"{p}{i}{k}",
        }
        for p in "abc"
        for i, v in enumerate(VISITS)
        for k in range(1, 5)
    ]
    rows[0]["digest"] = rows[12]["digest"]
    rows[16]["date"] = "2026-03-01"
    pairs, audit = clean(rows)
    assert set(pairs) == {"a", "b"} and not pairs["a"]["strict"]
    assert (
        audit["duplicate_files"] == 2 and audit["cross_id"] == audit["cross_visit"] == 1
    )
    assert audit["exclusions"] == {"mixed_dates": 1}
    assert not any(
        r["duplicate"] for v in pairs.values() for g in v["tasks"] for r in g
    )


def test_browser_and_safety():
    client = webapp(None).test_client()
    assert client.get("/").status_code == 200
    assert client.post("/analyze").status_code == 403
    headers = {"X-EEG-Lab": "local"}
    r = client.post("/analyze", data={"mode": "pair", "demo": 1}, headers=headers)
    assert (
        r.status_code == 200
        and len(r.json["records"]) == 10
        and r.json["predictions"] == []
    )
    assert "digest" not in r.text and "date" not in r.text
    r = client.post(
        "/analyze",
        data={"mode": "qc", "a": (BytesIO(synthetic()), "secret.edf")},
        headers=headers,
    )
    assert r.json["records"][0]["seconds"] == 48 and "secret" not in r.text
    assert (
        client.post(
            "/analyze",
            data={"mode": "first", "a": (BytesIO(b"fake"), "x")},
            headers=headers,
        ).status_code
        == 400
    )
    assert client.get("/", headers={"Host": "untrusted.example"}).status_code == 400


def test_repeat_refused():
    with pytest.raises(ValueError, match="копия"):
        analyze([[synthetic()] * 3], None)
    assert not analyze([[synthetic()]], None)["predictions"]


def test_complete_pipeline(tmp_path):
    for person in range(10):
        for i, v in enumerate(VISITS):
            folder = tmp_path / str(person) / v
            folder.mkdir(parents=True)
            for k in range(1, 4):
                data = synthetic(person * 100 + i * 10 + k, 24, False)
                (folder / str(k)).write_bytes(
                    data[:168] + f"0{i + 1}.01.26".encode() + data[176:]
                )
    (folder / "Покой.xlsx").write_bytes(b"ignored")
    assert len(scan(tmp_path)) == 61
    results = run(tmp_path, tmp_path / "results", permutations=1)
    assert results["models"]["spectrum"]["n"] == 10
    from eeglab.app import load_model

    model = load_model(tmp_path / "results" / "model.json")
    for mode, num in [("pair", 3), ("visit", 2), ("first", 1), ("qc", 0)]:
        assert len(analyze(demo(mode), model, mode)["predictions"]) == num
