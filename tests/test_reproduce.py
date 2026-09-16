"""End-to-end check that the released tables reproduce the reported numbers."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(tmp_path):
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "reproduce_paper.py"), "--json", str(out)],
                   check=True, capture_output=True)
    return json.loads(out.read_text())


def test_reported_numbers(tmp_path):
    r = _run(tmp_path)
    assert r["table_I"]["entries"] == 33 and r["table_I"]["within_1pp"] == 19
    assert r["cross_policy_reversal"] is True
    assert round(r["cosmos_development"]["acc"], 5) == 0.02191
    assert round(r["cosmos_development"]["rej"], 5) == 0.09736
    assert (r["uva_development"]["acc"], r["uva_development"]["rej"]) == (0.0049, 0.00925)

    s = r["heldout"]["summaries"]["all"]
    assert (s["candidates"], s["issued"], s["contradictions"]) == (28, 21, 0)
    assert abs(s["coverage"] - 0.75) < 1e-12
    assert s["deferred_labels"] == {"unresolved": 3, "degraded": 1, "acceptable": 3}
    assert r["heldout"]["summaries"]["Cosmos"]["matched"] == 14
    # Preregistered UVA run: HQQ W8 g64 scored 139/160 (-2.5 pp, 0.69 SE), an unresolved outcome.
    assert (s["matched"], s["issued_unresolved"]) == (20, 1)
    assert r["heldout"]["issued_unresolved"] == ["HQQ W8 g64 (UVA)"]
    assert abs(r["heldout"]["uva_w3_g128"]["z"] - 2.07) < 0.005
    assert abs(r["heldout"]["uva_w3_g128"]["fisher_p"] - 0.057) < 0.0005

    b = r["baselines"]
    assert b["shared deviation threshold <= 0.009"]["false_rejections"] == 6
    assert b["weight precision >= 4 bits"]["false_rejections"] == 5
    assert all(v["false_acceptances"] == 0 for v in b.values())

    assert all(v["contradictions"] == 0 for v in r["label_ordering"].values())
    assert abs(r["eps_sensitivity"]["largest_acceptable_loss_pp"] - 0.9833) < 1e-3

    lows = r["seed_sensitivity"]["bootstrap_lower"].values()
    assert round(min(lows), 4) == 0.0008 and round(max(lows), 4) == 0.0012
    assert set(r["seed_sensitivity"]["joint"].values()) == {"accept"}

    rb = r["robot"]
    assert rb["cup_max_p_high"] < 0.004 and rb["cubes_max_p_high"] < 0.002
    assert rb["cup_min_p_low"] > 0.05 and rb["cubes_min_p_low"] > 0.05
    assert [round(x, 1) for x in rb["cup_w3_newcombe_pp"]] == [-31.4, 11.0]
    assert [round(x, 1) for x in rb["cubes_w3_newcombe_pp"]] == [-26.6, 13.8]

    res = r["robot_resources"]
    assert [res[c]["median_ms"] for c in ["bf16", "W8A8", "W4A8-pg", "W4A4", "W4A8 (QServe)", "W3 (HQQ g64)"]] == \
        [2030, 1725, 2019, 1485, 1772, 2404]
    assert round(res["W4A4"]["speedup"], 2) == 1.37
