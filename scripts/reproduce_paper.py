#!/usr/bin/env python3
"""Recompute every reported number of the paper from the tables in data/.

Usage:  python scripts/reproduce_paper.py [--json results/reproduced.json]

Nothing here runs a policy: the tables are the recorded outcomes and offline
deviations. The script re-derives outcome labels, calibration thresholds,
decisions, scores, baselines, label-ordering checks, sensitivity analyses,
robot statistics, and robot resource figures.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from fractions import Fraction

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from prede import (ACCEPTABLE, DEGRADED, UNRESOLVED, calibrate, contradictions,  # noqa: E402
                   decide, label, summarize)
from prede.baselines import bit_width_rule, shared_threshold_rule  # noqa: E402
from prede.labels import observed_loss, z_score  # noqa: E402
from prede.stats import fisher_two_sided, newcombe  # noqa: E402

DATA = os.path.join(ROOT, "data")


def read(name):
    with open(os.path.join(DATA, name), newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{100 * x:.2f}"


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# --------------------------------------------------------------------------- Table I
def table_one(out):
    section("Table I: cross-model closed-loop results")
    rows = read("cross_model.csv")
    ref = {}
    for r in rows:
        if r["config"] == "bf16":
            ref[(r["model"], r["benchmark"])] = r
    within, total = 0, 0
    for r in rows:
        if r["in_table_summary"] != "yes":
            continue
        b = ref[(r["model"], r["benchmark"])]
        if r["successes"] and b["successes"]:
            loss = observed_loss(int(b["successes"]), int(b["episodes"]), int(r["successes"]), int(r["episodes"]))
        else:
            loss = (Fraction(b["value_pct"]) - Fraction(r["value_pct"])) / 100
        total += 1
        ok = loss <= Fraction(1, 100)
        within += ok
        print(f"  {r['model']:12s} {r['benchmark']:22s} {r['config']:5s} {r['value_pct']:>6s} "
              f"(ref {b['value_pct']})  loss {float(loss) * 100:+6.2f} pp  {'<=1pp' if ok else ''}")
    extra = {r["config"]: r["value_pct"] for r in rows if r["in_table_summary"].startswith("no")}
    print(f"\n  quantized entries: {total}; within one observed point: {within}")
    print(f"  additional Cosmos/LIBERO development rows: {extra}")
    out["table_I"] = {"entries": total, "within_1pp": within, "additional": extra}


def cross_policy(out):
    section("Cross-policy ordering reversal (Sec. III and V-B)")
    rows = {(r["policy"], r["config"]): r for r in read("cross_policy_deviation.csv")}
    fw, co = rows[("Fast-WAM-6B", "HQQ W3 g64")], rows[("Cosmos-2B", "HQQ W3 g64")]
    reversal = float(fw["deviation"]) < float(co["deviation"]) and float(fw["four_suite_loss_pp"]) > float(co["four_suite_loss_pp"])
    print(f"  Fast-WAM W3: deviation {float(fw['deviation']):.4f}, loss {fw['four_suite_loss_pp']} pp  ({fw['log']})")
    print(f"  Cosmos   W3: deviation {float(co['deviation']):.4f}, loss {co['four_suite_loss_pp']} pp  ({co['log']})")
    print(f"  smaller deviation with larger loss across policies: {reversal}")
    out["cross_policy_reversal"] = reversal


# --------------------------------------------------------------------------- calibration
def development(name, out_key, out):
    rows = read(name)
    labelled = []
    for r in rows:
        lab = label(int(r["ref_successes"]), int(r["ref_episodes"]), int(r["successes"]), int(r["episodes"]))
        loss = observed_loss(int(r["ref_successes"]), int(r["ref_episodes"]), int(r["successes"]), int(r["episodes"]))
        labelled.append((r["config"], float(r["deviation"]), lab, float(loss)))
        print(f"  {r['config']:12s} dev={float(r['deviation']):.5f}  loss={100 * float(loss):+7.3f} pp  -> {lab}")
    th = calibrate([(d, lab) for _, d, lab, _ in labelled])
    print(f"  thresholds: acc={th.acc:.5f}  rej={th.rej:.5f}  (valid={th.valid})")
    out[out_key] = {"labels": {c: lab for c, _, lab, _ in labelled}, "acc": th.acc, "rej": th.rej}
    return th, labelled


def eps_sensitivity(dev_labelled_counts, out):
    """Anchors as a function of eps_A with eps_R fixed at 2 pp (post hoc, Sec. V-D)."""
    rows = read("cosmos_development.csv")
    losses = [observed_loss(int(r["ref_successes"]), int(r["ref_episodes"]), int(r["successes"]), int(r["episodes"])) for r in rows]
    largest_acceptable = max(l for l in losses if l <= Fraction(1, 100))
    grid = sorted({largest_acceptable, *[Fraction(k, 1000) for k in range(1, 20)]})
    base = calibrate([(float(r["deviation"]), label(int(r["ref_successes"]), int(r["ref_episodes"]),
                                                     int(r["successes"]), int(r["episodes"]))) for r in rows])
    unchanged = []
    for eps in grid:
        th = calibrate([(float(r["deviation"]), label(int(r["ref_successes"]), int(r["ref_episodes"]),
                                                       int(r["successes"]), int(r["episodes"]), eps_a=eps)) for r in rows])
        unchanged.append((float(eps) * 100, (th.acc, th.rej) == (base.acc, base.rej)))
    lo = min(e for e, same in unchanged if same)
    print(f"  largest acceptable development loss: {100 * float(largest_acceptable):.3f} pp")
    print(f"  anchors unchanged for eps_A in [{lo:.3f}, 2) pp; changed below: "
          f"{[round(e, 1) for e, same in unchanged if not same]}")
    out["eps_sensitivity"] = {"largest_acceptable_loss_pp": 100 * float(largest_acceptable),
                              "unchanged_from_pp": lo, "unchanged_up_to_pp_exclusive": 2.0}


# --------------------------------------------------------------------------- held-out
def cosmos_heldout(th):
    ref = {int(r["seed"]): (int(r["successes"]), int(r["episodes"])) for r in read("cosmos_heldout_reference.csv")}
    items = []
    for r in read("cosmos_heldout.csv"):
        k, n = int(r["seed195_successes"]), int(r["seed195_episodes"])
        rk, rn = ref[195]
        if r["seed196_successes"]:  # pre-specified replicate: pool candidate and reference
            k += int(r["seed196_successes"]); n += int(r["seed196_episodes"])
            rk += ref[196][0]; rn += ref[196][1]
        items.append(dict(policy="Cosmos", config=r["config"], bits=int(r["weight_bits"]), batch=int(r["batch"]),
                          dev=float(r["deviation"]), recorded=r["decision_recorded"], k=k, n=n, rk=rk, rn=rn,
                          prior=r["prior_closed_loop_result"]))
    return items


def uva_heldout(th):
    ref = read("uva_heldout_reference.csv")[0]
    rk = int(ref["batch0_successes"]) + int(ref["batch1_successes"])
    rn = 2 * int(ref["episodes_per_batch"])
    items = []
    for r in read("uva_heldout.csv"):
        k = int(r["batch0_successes"]) + int(r["batch1_successes"])
        items.append(dict(policy="UVA", config=r["config"], bits=int(r["weight_bits"]), batch=1,
                          dev=float(r["deviation"]), recorded=r["decision_recorded"], k=k,
                          n=2 * int(r["episodes_per_batch"]), rk=rk, rn=rn, prior=r["prior_closed_loop_result"]))
    return items


def heldout(th_cos, th_uva, out):
    section("Held-out prediction (Fig. 2)")
    items = cosmos_heldout(th_cos) + uva_heldout(th_uva)
    for it in items:
        th = th_cos if it["policy"] == "Cosmos" else th_uva
        it["decision"] = decide(it["dev"], th)
        assert it["decision"] == it["recorded"], f"{it['config']}: recomputed {it['decision']} != recorded {it['recorded']}"
        it["label"] = label(it["rk"], it["rn"], it["k"], it["n"])
        it["loss_pp"] = 100 * float(observed_loss(it["rk"], it["rn"], it["k"], it["n"]))
        print(f"  {it['policy']:6s} {it['config']:12s} dev={it['dev']:.5f} {it['decision']:6s} "
              f"{it['k']:>3d}/{it['n']:<3d} ({100 * it['k'] / it['n']:5.1f}%) vs {it['rk']}/{it['rn']}  "
              f"loss {it['loss_pp']:+6.2f} pp -> {it['label']}" + ("   [prior closed-loop result]" if it["prior"] else ""))
    print("  (all recomputed decisions equal the recorded decisions)")

    res = {}
    for name, subset in [("Cosmos", [i for i in items if i["policy"] == "Cosmos"]),
                         ("UVA", [i for i in items if i["policy"] == "UVA"]),
                         ("all", items),
                         ("all, excluding candidates with prior closed-loop results", [i for i in items if not i["prior"]])]:
        s = summarize((i["decision"], i["label"]) for i in subset)
        res[name] = s
        print(f"\n  [{name}] candidates={s['candidates']} issued={s['issued']} coverage={100 * s['coverage']:.1f}% "
              f"matched={s['matched']} contradictions={s['contradictions']} issued-with-unresolved-outcome={s['issued_unresolved']}"
              f"\n      deferred outcome labels: {s['deferred_labels']}")
    unresolved_issued = [i["config"] + f" ({i['policy']})" for i in items if i["decision"] != "defer" and i["label"] == UNRESOLVED]
    print(f"\n  issued decisions with an unresolved outcome: {unresolved_issued or 'none'}")
    prior = [f"{i['policy']} {i['config']}: {i['prior']}" for i in items if i["prior"]]
    print("  candidates with closed-loop results recorded before their predictions:")
    for p in prior:
        print("    -", p)

    w3 = next(i for i in items if i["policy"] == "UVA" and i["config"] == "HQQ W3 g128")
    z = z_score(w3["rk"], w3["rn"], w3["k"], w3["n"])
    p = fisher_two_sided(w3["k"], w3["n"], w3["rk"], w3["rn"])
    print(f"\n  UVA HQQ W3 g128: z={z:.2f}, two-sided Fisher p={p:.3f}")
    out["heldout"] = {"summaries": res, "issued_unresolved": unresolved_issued, "prior_closed_loop": prior,
                      "uva_w3_g128": {"z": z, "fisher_p": p},
                      "candidates": [{k: v for k, v in i.items() if k != "recorded"} for i in items]}
    return items


def baselines(items, out):
    section("Post hoc binary baselines (Fig. 2 caption)")
    res = {}
    for name, rule in [("shared deviation threshold <= 0.009", lambda i: shared_threshold_rule(i["dev"], 0.009)),
                       ("weight precision >= 4 bits", lambda i: bit_width_rule(i["bits"], 4))]:
        s = summarize((rule(i), i["label"]) for i in items)
        fr = sum(1 for i in items if rule(i) == "reject" and i["label"] == ACCEPTABLE)
        fa = sum(1 for i in items if rule(i) == "accept" and i["label"] == DEGRADED)
        res[name] = {"coverage": s["coverage"], "false_rejections": fr, "false_acceptances": fa,
                     "unresolved_outcomes": s["issued_unresolved"]}
        print(f"  {name:38s} coverage={100 * s['coverage']:.0f}%  FR={fr}  FA={fa}  unresolved outcomes={s['issued_unresolved']}")
    pre = summarize((i["decision"], i["label"]) for i in items)
    print(f"  {'PreDE':38s} coverage={100 * pre['coverage']:.0f}%  FR={pre['contradictions']}  (contradictions of either kind)")
    out["baselines"] = res


def ordering(dev_cos, dev_uva, items, out):
    section("Label ordering (Sec. V-C)")
    res = {}
    sets = {
        "Cosmos development": [(c, d, lab) for c, d, lab, _ in dev_cos],
        "Cosmos held-out": [(i["config"], i["dev"], i["label"]) for i in items if i["policy"] == "Cosmos"],
        "UVA development": [(c, d, lab) for c, d, lab, _ in dev_uva],
        "UVA held-out": [(i["config"], i["dev"], i["label"]) for i in items if i["policy"] == "UVA"],
    }
    sets["Cosmos pooled"] = sets["Cosmos development"] + sets["Cosmos held-out"]
    sets["UVA pooled"] = sets["UVA development"] + sets["UVA held-out"]
    for name, s in sets.items():
        acc = [d for _, d, lab in s if lab == ACCEPTABLE]
        deg = [d for _, d, lab in s if lab == DEGRADED]
        c = contradictions(s)
        res[name] = {"max_acceptable": max(acc), "min_degraded": min(deg), "contradictions": len(c)}
        print(f"  {name:20s} max acceptable {max(acc):.6f}  min degraded {min(deg):.6f}  contradictions {len(c)}")
    out["label_ordering"] = res


# --------------------------------------------------------------------------- sensitivity
def seed_sensitivity(out):
    section("Seed and frame sensitivity (Sec. V-D)")
    acc0, rej0 = 0.02191, 0.09736
    rows = read("seed_sensitivity.csv")
    D = {(r["mode"], int(r["seed"])): (float(r["l1_mean"]), np.array(json.loads(r["per_obs"]))) for r in rows}
    seeds = sorted({s for _, s in D})
    names = {"weightonly_w4_rtn_perchannel": "RTN W4 pc", "hqq_real_w2": "HQQ W2 g64",
             "weightonly_w3_rtn_group_g128": "RTN W3 g128 (acceptance anchor)",
             "weightonly_w3_rtn_perchannel": "RTN W3 pc (rejection anchor)"}
    res = {"frozen_anchors": {}, "joint": {}, "bootstrap_lower": {}}
    for m, nm in names.items():
        ds = [D[(m, s)][0] for s in seeds]
        decs = ["accept" if d <= acc0 else ("reject" if d >= rej0 else "defer") for d in ds]
        cv = 100 * np.std(ds, ddof=1) / np.mean(ds)
        res["frozen_anchors"][nm] = {"cv_pct": cv, "decisions": sorted(set(decs))}
        print(f"  {nm:32s} cv={cv:.1f}%  decisions under frozen anchors: {sorted(set(decs))}")
    for s in seeds:
        a = D[("weightonly_w3_rtn_group_g128", s)][0]
        r = D[("weightonly_w3_rtn_perchannel", s)][0]
        c = D[("weightonly_w4_rtn_perchannel", s)][0]
        dec = "accept" if c <= a else ("reject" if c >= r else "defer")
        res["joint"][s] = dec
        print(f"  seed {s}: joint remeasurement -> RTN W4 pc {dec} (ratio to acceptance anchor {c / a:.3f})")
    rng = np.random.default_rng(0)  # identical to the original analysis script

    def paired_ci(x, y, B=5000, groups=8):
        n = len(x)
        g = np.arange(n) * groups // n  # contiguous frames -> 8 trajectory groups
        diffs = []
        for _ in range(B):
            gs = rng.integers(0, groups, groups)
            idx = np.concatenate([np.where(g == k)[0] for k in gs])
            diffs.append(x[idx].mean() - y[idx].mean())
        return np.percentile(diffs, [2.5, 97.5])

    for s in seeds:
        a = D[("weightonly_w3_rtn_group_g128", s)][1]
        c = D[("weightonly_w4_rtn_perchannel", s)][1]
        lo, hi = paired_ci(a, c)
        res["bootstrap_lower"][s] = float(lo)
        print(f"  seed {s}: paired trajectory bootstrap of (anchor - RTN W4 pc): 95% CI [{lo:+.4f}, {hi:+.4f}]")
    lows = list(res["bootstrap_lower"].values())
    print(f"  lower bounds range {min(lows):.4f} to {max(lows):.4f} (all positive: {min(lows) > 0})")
    out["seed_sensitivity"] = res


# --------------------------------------------------------------------------- robot
def robot(out):
    section("Real robot (Table II and Sec. V-E)")
    rows = read("robot_outcomes.csv")
    res = {}
    for task in ("cup", "cubes"):
        ref = next(r for r in rows if r["task"] == task and r["config"] == "bf16")
        rk, rn = int(ref["successes"]), int(ref["trials"])
        high, low = [], []
        for r in rows:
            if r["task"] != task or r["config"] == "bf16":
                continue
            k, n = int(r["successes"]), int(r["trials"])
            p = fisher_two_sided(k, n, rk, rn)
            lo, hi = newcombe(k, n, rk, rn)
            (high if r["group"] == "high" else low).append(p)
            print(f"  {task:5s} {r['config']:14s} {r['deviation_mm']:>6s} mm  {k:>2d}/{n}  "
                  f"diff {100 * (k / n - rk / rn):+6.1f} pp  Newcombe [{100 * lo:+.1f}, {100 * hi:+.1f}]  Fisher p={p:.4f}  ({r['group']})")
            if r["config"].startswith("W3"):
                res[f"{task}_w3_newcombe_pp"] = [100 * lo, 100 * hi]
        res[f"{task}_max_p_high"] = max(high)
        res[f"{task}_min_p_low"] = min(low)
        print(f"  {task}: largest Fisher p among high-deviation configurations {max(high):.4f}; "
              f"smallest among low-deviation configurations {min(low):.3f}")
    out["robot"] = res


def robot_resources(out):
    section("Robot resources (Table III)")
    q = defaultdict(list)
    for r in read("robot_cup_query_times.csv"):
        q[r["config"]].append(float(r["query_time_s"]))
    mem = {r["config"]: float(r["peak_allocated_gb"]) for r in read("robot_peak_memory.csv")}
    base = statistics.median(q["bf16"])
    res = {}
    for cfg in ["bf16", "W8A8", "W4A8-pg", "W4A4", "W4A8 (QServe)", "W3 (HQQ g64)"]:
        med = statistics.median(q[cfg])
        res[cfg] = {"median_ms": round(1000 * med), "speedup": base / med, "peak_gb": mem[cfg], "queries": len(q[cfg])}
        print(f"  {cfg:14s} {1000 * med:6.0f} ms  {base / med:.2f}x  {mem[cfg]:.2f} GB   ({len(q[cfg])} queries)")
    w4 = res["W4A4"]
    print(f"  W4A4 peak-memory reduction: {100 * (1 - w4['peak_gb'] / res['bf16']['peak_gb']):.1f}%")
    out["robot_resources"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(ROOT, "results", "reproduced.json"))
    args = ap.parse_args()
    out = {}
    table_one(out)
    cross_policy(out)
    section("Calibration: Cosmos development set")
    th_cos, dev_cos = development("cosmos_development.csv", "cosmos_development", out)
    eps_sensitivity(dev_cos, out)
    section("Calibration: UVA development set")
    th_uva, dev_uva = development("uva_development.csv", "uva_development", out)
    items = heldout(th_cos, th_uva, out)
    baselines(items, out)
    ordering(dev_cos, dev_uva, items, out)
    seed_sensitivity(out)
    robot(out)
    robot_resources(out)
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
