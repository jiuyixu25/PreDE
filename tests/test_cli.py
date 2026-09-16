import json
import os

import numpy as np
import pytest

from prede.cli import main

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "cosmos_libero")


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def test_calibrate_example_gives_paper_thresholds(capsys, tmp_path):
    thr = tmp_path / "thresholds.json"
    code, out, _ = run(capsys, "calibrate", os.path.join(EXAMPLE, "development.csv"), "-o", thr)
    assert code == 0
    t = json.loads(thr.read_text())
    assert (t["acc"], t["rej"], t["valid"]) == (0.02191, 0.09736, True)
    labels = [r["label"] for r in t["development"]]
    assert labels.count("acceptable") == 5 and labels.count("degraded") == 1
    assert "delta_acc = 0.02191" in out and "delta_rej = 0.09736" in out


def test_decide_and_score_example(capsys, tmp_path):
    thr = tmp_path / "thresholds.json"
    run(capsys, "calibrate", os.path.join(EXAMPLE, "development.csv"), "-o", thr)
    dec = tmp_path / "decisions.csv"
    code, out, _ = run(capsys, "decide", thr, os.path.join(EXAMPLE, "candidates.csv"), "-o", dec)
    assert code == 0
    rows = [line.split(",")[-1] for line in dec.read_text().splitlines()[1:]]
    assert rows == ["accept", "defer", "defer", "reject"]
    code, out, _ = run(capsys, "score", thr, os.path.join(EXAMPLE, "heldout_results.csv"), "--reference", "97/100")
    assert code == 0
    assert "2 of 4 candidates received a decision (coverage 50.0%): 2 matched, 0 contradicted" in out
    assert "2 deferred (1 degraded, 1 unresolved)" in out


def test_decide_with_literal_thresholds(capsys):
    code, out, _ = run(capsys, "decide", "0.02,0.1", "a=0.02", "b=0.05", "0.1")
    assert code == 0
    assert "1 accept, 1 reject, 1 defer" in out


def test_label_boundaries(capsys):
    assert run(capsys, "label", "97/100", "96/100")[1].strip().endswith("acceptable")
    assert run(capsys, "label", "97/100", "92/100")[1].strip().endswith("unresolved")
    assert run(capsys, "label", "97/100", "64/100")[1].strip().endswith("degraded")
    assert run(capsys, "label", "97/100", "95/100", "--eps-a", "0.02", "--eps-r", "0.05")[1].strip().endswith(
        "acceptable")


def test_ordering_violation_defers_everything(capsys, tmp_path):
    dev = tmp_path / "dev.csv"
    dev.write_text("name,deviation,successes,episodes\nlow,0.01,50,100\nhigh,0.02,97,100\n")
    thr = tmp_path / "t.json"
    code, out, _ = run(capsys, "calibrate", dev, "--reference", "97/100", "-o", thr)
    assert code == 0 and "high  >=  low" in out
    assert json.loads(thr.read_text())["valid"] is False
    assert "0 accept, 0 reject, 1 defer" in run(capsys, "decide", thr, "x=0.0")[1]


def test_missing_reference_is_an_input_error(capsys, tmp_path):
    dev = tmp_path / "dev.csv"
    dev.write_text("name,deviation,successes,episodes\nq,0.01,50,100\n")
    code, _, err = run(capsys, "calibrate", dev)
    assert code == 2 and "--reference" in err


def test_deviation_from_dump(capsys, tmp_path):
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(4, 8, 7))
    cand = ref + rng.normal(scale=0.01, size=ref.shape)
    np.savez(tmp_path / "dump.npz", ref=ref, q=cand)
    code, out, _ = run(capsys, "deviation", tmp_path / "dump.npz")
    assert code == 0 and float(out) == pytest.approx(np.abs(cand - ref).mean(), rel=1e-5)
    np.save(tmp_path / "ref.npy", ref)
    np.save(tmp_path / "cand.npy", cand)
    code, out, _ = run(capsys, "deviation", tmp_path / "ref.npy", tmp_path / "cand.npy", "--components", "0", "1", "2")
    assert code == 0 and float(out) == pytest.approx(np.abs(cand - ref)[..., :3].mean(), rel=1e-5)
