"""Offline action deviation (Eq. 2 of the paper) for Cosmos Policy on a fixed LIBERO observation log.

The log holds COSMOS_OBS_PER_SUITE observations (default 8) captured from bf16 rollouts in
each of the four LIBERO suites (32 in total). The bf16 run captures the log and caches the
reference action chunks; every other run replays the same observations with the same
action-generation seed and reports the mean absolute component deviation, pooled and per suite.

USAGE (from the cosmos-policy repository root, with this file in quant/)
    capture log + reference:  QUANT_MODE=bf16 python quant/measure_deviation.py
    one configuration:        QUANT_MODE=weightonly QUANT_WBITS=4 QUANT_METHOD=rtn_perchannel python quant/measure_deviation.py
    development set:          python quant/measure_deviation.py --all
Environment: COSMOS_SEED (action-generation seed, default 195), COSMOS_REUSE_OBS=1 (replay an
existing log with a new seed), COSMOS_DEVIATION_CSV (output table).
"""
import os
import pickle
import subprocess
import sys

REPO = os.environ.get("COSMOS_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "quant"))

OBS = os.path.join(REPO, "quant/results/cosmos_multiobs.pkl")
REF = os.path.join(REPO, f"quant/results/cosmos_multiobs_ref_s{int(os.environ.get('COSMOS_SEED','195'))}.npz")
OUT = os.environ.get("COSMOS_DEVIATION_CSV", os.path.join(REPO, "quant/results/cosmos_deviation.csv"))
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
N_PER_SUITE = int(os.environ.get("COSMOS_OBS_PER_SUITE", "8"))
for _d in {os.path.dirname(OBS), os.path.dirname(OUT)}:
    os.makedirs(_d or ".", exist_ok=True)

MODES = [
    ("w8a8", {}), ("w4a8_pg", {}), ("w4a4_svdq", {}),
    ("hqq_real", {"QUANT_WBITS": "3", "QUANT_GROUP": "64"}),
    ("hqq_real", {"QUANT_WBITS": "4", "QUANT_GROUP": "64"}),
    ("weightonly", {"QUANT_WBITS": "3", "QUANT_METHOD": "rtn_group", "QUANT_GROUP": "128"}),
    ("weightonly", {"QUANT_WBITS": "3", "QUANT_METHOD": "rtn_perchannel"}),
]

if "--all" in sys.argv:
    env0 = dict(os.environ)
    for f in (OUT,):
        if os.path.exists(f):
            os.rename(f, f + ".bak")
    subprocess.run([sys.executable, __file__], env={**env0, "QUANT_MODE": "bf16"}, check=True)
    for mode, extra in MODES:
        subprocess.run([sys.executable, __file__], env={**env0, "QUANT_MODE": mode, **extra}, check=False)
    print(open(OUT).read())
    sys.exit(0)

import csv  # noqa: E402
import numpy as np  # noqa: E402
from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig, prepare_observation
from cosmos_policy.experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action
from cosmos_policy.experiments.robot.cosmos_utils import (
    get_action, get_model, load_dataset_stats, init_t5_text_embeddings_cache)
from libero.libero import benchmark

SEED = int(os.environ.get("COSMOS_SEED", "195"))
cfg = PolicyEvalConfig(
    config="cosmos_predict2_2b_480p_libero__inference_only", ckpt_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
    config_file="cosmos_policy/config/config.py",
    dataset_stats_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json",
    t5_text_embeddings_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl",
    use_wrist_image=True, use_proprio=True, normalize_proprio=True, unnormalize_actions=True,
    chunk_size=16, num_open_loop_steps=16, trained_with_image_aug=True, use_jpeg_compression=True, flip_images=True,
    num_denoising_steps_action=5, num_denoising_steps_future_state=1, num_denoising_steps_value=1)
ds = load_dataset_stats(cfg.dataset_stats_path)
init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
model, _ = get_model(cfg)
model.eval()

mode = os.environ.get("QUANT_MODE", "bf16")
_wbits = os.environ.get("QUANT_WBITS", "16")
_is_ref = mode in ("bf16", "") or (mode == "weightonly" and _wbits == "16")


def capture():
    """Roll out bf16 in the real env and record observations spanning all four suites."""
    recs = []
    bd = benchmark.get_benchmark_dict()
    for suite in SUITES:
        bench = bd[suite]()
        for task_id in range(min(2, bench.n_tasks)):          # 2 tasks per suite
            task = bench.get_task(task_id)
            env, desc = get_libero_env(task, cfg.model_family if hasattr(cfg, "model_family") else "cosmos", 256)
            try:
                env.reset()
                o = env.set_init_state(bench.get_task_init_states(task_id)[0])
                for _ in range(10):
                    o, _, _, _ = env.step(get_libero_dummy_action("cosmos"))
                got = 0
                while got < max(1, N_PER_SUITE // 2):
                    ob = prepare_observation(o, 256, cfg.flip_images)
                    recs.append((suite, desc, ob))
                    out = get_action(cfg, model, ds, ob, desc, seed=SEED,
                                     num_denoising_steps_action=5,
                                     generate_future_state_and_value_in_parallel=False)
                    acts = np.stack(out["actions"]).astype(np.float64)
                    got += 1
                    done = False
                    for a in acts[: cfg.num_open_loop_steps]:
                        o, _, done, _ = env.step(a.tolist())
                        if done:
                            break
                    if done:
                        break
            finally:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
            print(f"  [{suite} task{task_id}] captured {len(recs)} so far", flush=True)
    return recs


def actions_for(recs):
    out = []
    for suite, desc, ob in recs:
        r = get_action(cfg, model, ds, ob, desc, seed=SEED, num_denoising_steps_action=5,
                       generate_future_state_and_value_in_parallel=False)
        out.append(np.stack(r["actions"]).astype(np.float64))
    return out


tag = mode + (f"_w{_wbits}" if mode in ("hqq_real", "weightonly") and _wbits != "16" else "")
if mode == "weightonly" and _wbits != "16":
    m = os.environ.get("QUANT_METHOD", "rtn_perchannel")
    tag += f"_{m}" + (f"_g{os.environ.get('QUANT_GROUP', '128')}" if m != "rtn_perchannel" else "")

if _is_ref:
    if os.environ.get("COSMOS_REUSE_OBS", "0") == "1":
        recs = pickle.load(open(OBS, "rb"))          # fixed log: regenerate reference at this SEED only
        print(f"[reuse] {len(recs)} cached observations, SEED={SEED}", flush=True)
    else:
        recs = capture()
        with open(OBS, "wb") as f:
            pickle.dump(recs, f)
    ref = actions_for(recs)
    np.savez(REF, **{f"a{i}": a for i, a in enumerate(ref)},
             suites=np.array([r[0] for r in recs]))
    print(f"[capture] {len(recs)} observations across {len(set(r[0] for r in recs))} suites -> {OBS}", flush=True)
    print(f"[proxy-multiobs] {tag}: reference saved", flush=True)
    sys.exit(0)

from quant_apply import apply_quant_from_env  # noqa: E402
apply_quant_from_env(model)
recs = pickle.load(open(OBS, "rb"))
z = np.load(REF, allow_pickle=True)
ref = [z[f"a{i}"] for i in range(len(recs))]
cur = actions_for(recs)
per_suite = {}
alld = []
for (suite, _, _), a, b in zip(recs, cur, ref):
    d = np.abs(a - b)
    per_suite.setdefault(suite, []).append(d)
    alld.append(d)
allc = np.concatenate([d.reshape(-1, d.shape[-1]) for d in alld], axis=0)
import json  # noqa: E402
row = {"mode": tag, "seed": SEED, "n_obs": len(recs), "l1_mean": float(allc.mean()),
       "l1_p95": float(np.percentile(allc, 95)), "l1_max": float(allc.max()),
       "per_obs": json.dumps([float(d.mean()) for d in alld])}
for s in SUITES:
    v = per_suite.get(s)
    row[f"l1_{s}"] = float(np.concatenate([x.reshape(-1, x.shape[-1]) for x in v]).mean()) if v else ""
new = not os.path.exists(OUT)
with open(OUT, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row))
    if new:
        w.writeheader()
    w.writerow(row)
print("[proxy-multiobs] " + "  ".join(f"{k}={v}" for k, v in row.items()), flush=True)
