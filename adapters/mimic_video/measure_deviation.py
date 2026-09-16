#!/usr/bin/env python
"""Offline action deviation (Eq. 2 of the paper) for mimic-video on real LIBERO observations.

Phase 1 runs the first episode of the first --n_tasks tasks with the bf16 policy and records the
exact inputs of every Video2World2ActionPipeline call (the policy boundary inside
VAMInference._query_policy) together with the bf16 action. Phase 2 applies
mimic_quant.apply_quant_from_env to the same pipeline and replays the recorded inputs, restoring
the torch and CUDA random state around each call, and reports mean/max |a_q - a_bf16|.

Replay is faithful because the input tensors are rebuilt per query and never mutated, the
text embedding comes from the precomputed MIMIC_T5_CACHE, and the samplers are seeded explicitly.

Place this file in mimic-video/eval/libero/ (next to run.py and mimic_quant.py) and set
MIMIC_CKPT_DIR to the checkpoint directory of the upstream release.
"""
import argparse
import os
import sys
from pathlib import Path

# EGL must be configured before any mujoco import (glx crashes headless).
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
EVAL_DIR = os.environ.get("MIMIC_EVAL_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{EVAL_DIR}/LIBERO")  # same as PYTHONPATH=LIBERO in mimic_phase4.sh
sys.path.insert(0, EVAL_DIR)              # for `import run` / `import mimic_quant`
os.environ.setdefault("MIMIC_T5_CACHE", os.path.join(EVAL_DIR, "t5_cache_libero_spatial.pt"))
os.environ["QUANT_MODE"] = "bf16"         # run.py's builder must NOT auto-quantize at load

import torch  # noqa: E402
import run    # noqa: E402  (imports mujoco/libero -> env vars above must be set first)

CKPT = os.environ.get("MIMIC_CKPT_DIR", os.path.join(EVAL_DIR, "..", "..", "model", "checkpoints"))
EXP = ("w2a_libero_spatial_full_v2w_libero_spatial_agentview_lora_rank256_"
       "lr1.778e-04_bsz32_iter_000007540_fused_lr1.000e-04_layer20_bsz128")
VID = f"{CKPT}/video_backbone/v2w_libero_spatial_agentview_lora_rank256_lr1.778e-04_bsz32_iter_000007540_fused.pt"
ACT = f"{CKPT}/action_decoder/{EXP}_iter_000051212.pt"
STATS = f"{CKPT}/dataset_statistics/libero_spatial_full.json"
EXP = os.environ.get("MIMIC_EXP", EXP)
VID = os.environ.get("MIMIC_VID", VID)
ACT = os.environ.get("MIMIC_ACT", ACT)
STATS = os.environ.get("MIMIC_STATS", STATS)


class Recorder:
    """Shim replacing VAMInference.model. Video2World2ActionPipeline defines
    __call__ directly (not nn.Module.forward), so patching .forward would be a
    no-op; swapping the *instance attribute* intercepts run.py:187 cleanly."""

    def __init__(self, real):
        self.real, self.records = real, []

    def __call__(self, *args, **kw):
        assert not args, "pipeline is called kwargs-only at run.py:187"
        kw = dict(kw)
        # CUDA graphs would bake bf16 weight pointers and poison the post-swap
        # replay (or hold freed memory); force eager on BOTH record and replay.
        kw["use_cuda_graphs"] = False
        stored = {k: (v.detach().clone().cpu() if torch.is_tensor(v) else v) for k, v in kw.items()}
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
        out = self.real(**kw)                      # bf16 forward, exactly as run.py
        self.records.append((stored, rng, out.detach().float().cpu()))
        return out


def rollout_bf16(policy, rec, suite_name, n_tasks, queries_per_task):
    bench = run.benchmark.get_benchmark_dict()[suite_name]()
    max_steps = run.LIBERO_SUITE_MAX_STEPS.get(suite_name, 300)
    for task_id in range(min(n_tasks, bench.n_tasks)):
        env, desc = run.get_libero_env(bench.get_task(task_id))
        try:
            env.reset()
            obs = env.set_init_state(bench.get_task_init_states(task_id)[0])  # 1st episode only
            policy.reset(desc)
            base = len(rec.records)
            for _ in range(10):  # settle physics, same as run.py num_steps_wait=10
                obs, _, done, _ = env.step(run.DUMMY_ACTION)
            for _ in range(max_steps):
                if len(rec.records) - base >= queries_per_task:
                    break
                action = policy.step(run.get_libero_image(obs), desc, obs)
                obs, _, done, _ = env.step(action.tolist())
                if done:
                    break
            print(f"[task {task_id}] '{desc[:52]}' queries={len(rec.records) - base}", flush=True)
        finally:
            env.close()


def replay_quant(pipeline, records, collect=None):
    diffs = []
    for i, (kw, (rng_cpu, rng_cuda), ref) in enumerate(records):
        torch.set_rng_state(rng_cpu)          # same noise draws as the bf16 pass
        torch.cuda.set_rng_state(rng_cuda)
        live = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in kw.items()}
        with torch.no_grad():
            out = pipeline(**live).detach().float().cpu()
        if collect is not None:
            collect.append(out)
        d = (out - ref).abs()
        diffs.append(d.reshape(-1, d.shape[-1]))  # [T, action_dim]
        print(f"[replay {i:02d}] mean|d|={d.mean().item():.6f} max|d|={d.max().item():.6f}", flush=True)
    return torch.cat(diffs, dim=0)


def main():
    ap = argparse.ArgumentParser(description="bf16-vs-W4A4 offline action L1 (spatial ckpts)")
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--n_tasks", type=int, default=4)
    ap.add_argument("--queries_per_task", type=int, default=16)
    ap.add_argument("--stop_step", type=int, default=35)  # --vam_stop_video_denoising_step
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quant_mode", default="w4a4_svdq")
    ap.add_argument("--quant_scope", default="backbone")
    ap.add_argument("--dump_npz", default="", help="save (n,T,D) bf16 ref + quant chunks")
    args = ap.parse_args()

    run.set_seed_everywhere(args.seed)  # identical determinism setup to run.py
    policy = run.VAMInference(
        EXP, VID, ACT, Path(STATS),
        img_horizon=5, lowdim_horizon=1,
        stop_video_denoising_step=args.stop_step,
        num_execute_actions=5,
        rollout_dir=Path("./proxy_l1_unused"),  # stored by VAMInference but never touched
    )
    pipeline = policy.model      # the real bf16 Video2World2ActionPipeline
    rec = Recorder(pipeline)
    policy.model = rec           # policy-boundary intercept (run.py:187)

    rollout_bf16(policy, rec, args.suite, args.n_tasks, args.queries_per_task)
    n = len(rec.records)
    if n == 0:
        print("MIMIC_L1_RESULT mean=nan max=nan n=0", flush=True)
        return
    print(f"[record] captured {n} policy queries; applying quant in place...", flush=True)

    os.environ["QUANT_MODE"] = args.quant_mode    # read by apply_quant_from_env
    os.environ["QUANT_SCOPE"] = args.quant_scope
    if "MIMIC_QUANT_DRAW_SEED" in os.environ:
        _ds = int(os.environ["MIMIC_QUANT_DRAW_SEED"])
        torch.manual_seed(_ds)
        torch.cuda.manual_seed_all(_ds)
        print(f"[QUANT-DRAW] pinned seed={_ds}", flush=True)
    import mimic_quant
    mimic_quant.apply_quant_from_env(pipeline)    # swaps backbone Linears in place
    torch.cuda.empty_cache()

    qouts = [] if args.dump_npz else None
    flat = replay_quant(pipeline, rec.records, collect=qouts)    # [(n*T), action_dim] abs diffs
    if args.dump_npz:
        import numpy as np
        np.savez(args.dump_npz,
                 ref=torch.stack([r[2].squeeze(0) for r in rec.records]).numpy(),
                 q=torch.stack([o.squeeze(0) for o in qouts]).numpy())
        print(f"MIMIC_DUMP_SAVED {args.dump_npz} n={len(qouts)}", flush=True)
    print("per-dim mean |a_q - a_bf16|:", [f"{v:.6f}" for v in flat.mean(dim=0).tolist()], flush=True)
    print(f"MIMIC_L1_RESULT mean={flat.mean().item():.6f} max={flat.max().item():.6f} n={n}", flush=True)


if __name__ == "__main__":
    main()
