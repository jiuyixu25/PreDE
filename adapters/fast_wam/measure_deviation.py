"""Offline action deviation (Eq. 2 of the paper) for Fast-WAM on real LIBERO observations.

1. Drive a LIBERO rollout with the bf16 policy, recording each observation passed to
   _predict_action_chunk, the random state at that moment, and the bf16 action chunk.
2. Quantize the DiT with the same applier as the closed-loop runs (fastwam_quant.py).
3. Replay the recorded observations with the random state restored and report the mean,
   p95, and max |a_q - a_bf16|.

The deviations cited in the paper use --suite libero_spatial with the defaults below
(14 recorded queries of 32 action steps). Requires the patched Fast-WAM checkout
(patches/fastwam.diff) in FASTWAM_REPO.
"""
import argparse
import copy
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FASTWAM = os.environ["FASTWAM_REPO"]
CK = os.environ.get("FASTWAM_CKPT_DIR", f"{FASTWAM}/checkpoints")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastwam_quant  # noqa: E402
sys.path.insert(0, f"{FASTWAM}/src")
sys.path.insert(0, FASTWAM)
sys.path.insert(0, f"{FASTWAM}/experiments/libero")

import numpy as np  # noqa: E402
import torch  # noqa: E402



def build(suite, seed):
    """Model + processor + a predict closure, composed exactly as the eval manager does."""
    os.chdir(FASTWAM)
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from experiments.libero import eval_libero_single as EV
    from experiments.libero.libero_utils import LIBERO_ENV_RESOLUTION
    from libero.libero import benchmark

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=f"{FASTWAM}/configs", version_base="1.3"):
        cfg = compose(config_name="sim_libero", overrides=[
            "task=libero_uncond_2cam224_1e-4",
            f"ckpt={CK}/libero_uncond_2cam224.pt",
            f"EVALUATION.dataset_stats_path={CK}/libero_uncond_2cam224_dataset_stats.json",
            f"EVALUATION.task_suite_name={suite}",
            "EVALUATION.task_id=0", "EVALUATION.num_trials=1",
            "EVALUATION.output_dir=" + os.path.join(__import__("tempfile").gettempdir(), "fastwam_deviation_out"),
            "gpu_id=0", f"seed={seed}",
        ])

    model_device = EV._resolve_eval_device(cfg)
    model_dtype = EV._mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = EV.instantiate(cfg.model, model_dtype=model_dtype, device="cpu")
    EV._load_model_checkpoint(model, str(cfg.ckpt))
    _te = model.text_encoder
    model.text_encoder = None                       # keep T5 off the GPU (same as eval)
    model = model.to(model_device).eval()
    model.device = torch.device(model_device)

    if _te is not None:                             # T5 offload + per-prompt cache, as in eval
        _te = _te.float().eval()
        _cache = {}

        def _encode_prompt_cpu(prompt):
            key = tuple(prompt) if isinstance(prompt, (list, tuple)) else str(prompt)
            if key not in _cache:
                ids, mask = model.tokenizer(prompt, return_mask=True, add_special_tokens=True)
                ids, mask = ids.cpu(), mask.cpu().to(dtype=torch.bool)
                with torch.no_grad():
                    emb = _te(ids, mask)
                for _i, _v in enumerate(mask.gt(0).sum(dim=1).long()):
                    emb[_i, _v:] = 0
                _cache[key] = (emb.to(device=model_device, dtype=model_dtype),
                               torch.ones_like(mask, dtype=torch.bool, device=model_device))
            return _cache[key]

        model.encode_prompt = _encode_prompt_cpu

    processor = EV.instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(
        EV.load_dataset_stats_from_json(str(EV._resolve_dataset_stats_path(cfg))))
    ah = cfg.EVALUATION.get("action_horizon", None)
    action_horizon = int(ah) if ah is not None else int(cfg.data.train.num_frames) - 1
    vsz = cfg.data.train.get("video_size", [224, 224])

    def predict(obs, desc):
        with torch.no_grad():
            out = EV._predict_action_chunk(obs, desc, model, processor, cfg,
                                           action_horizon=action_horizon,
                                           input_w=int(vsz[1]), input_h=int(vsz[0]),
                                           model_device=model_device)
        return np.asarray(out[0], dtype=np.float64)

    return model, predict, cfg, EV, benchmark, int(LIBERO_ENV_RESOLUTION)


def rollout_bf16(predict, benchmark, resolution, suite, seed, n_tasks, queries_per_task):
    """Real rollout; record (obs, rng, bf16 action chunk) at every policy query."""
    from experiments.libero.libero_utils import get_libero_env
    bench = benchmark.get_benchmark_dict()[suite]()
    records = []
    for task_id in range(min(n_tasks, bench.n_tasks)):
        task = bench.get_task(task_id)
        env, _desc = get_libero_env(task, resolution, seed)   # returns (env, task_description)
        try:
            env.reset()
            obs = env.set_init_state(bench.get_task_init_states(task_id)[0])
            for _ in range(5):                       # settle physics (cfg num_steps_wait)
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
            got = 0
            while got < queries_per_task:
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
                stored = copy.deepcopy(obs)
                acts = predict(obs, task.language)
                records.append((stored, rng, task.language, acts))
                got += 1
                done = False
                for a in acts:                       # execute the chunk, as the eval does
                    obs, _, done, _ = env.step(np.asarray(a, dtype=np.float64).tolist())
                    if done:
                        break
                if done:
                    break
            print(f"[task {task_id}] '{task.language[:48]}' queries={got}", flush=True)
        finally:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
    return records


def replay(predict, records, collect=None):
    diffs = []
    for i, (obs, (rng_cpu, rng_cuda), desc, ref) in enumerate(records):
        torch.set_rng_state(rng_cpu)                 # identical noise draws as the bf16 pass
        torch.cuda.set_rng_state(rng_cuda)
        out = predict(obs, desc)
        if collect is not None:
            collect.append(out)
        d = np.abs(out - ref)
        diffs.append(d.reshape(-1, d.shape[-1]))
        print(f"[replay {i:02d}] mean|d|={d.mean():.6f} max|d|={d.max():.6f}", flush=True)
    return np.concatenate(diffs, axis=0)


def main():
    ap = argparse.ArgumentParser(description="FastWAM-6B offline action-L1 (bf16 vs quantized)")
    ap.add_argument("--setting", required=True, choices=["W3", "W4A4", "W4-wt", "W2"])
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--n_tasks", type=int, default=4)
    ap.add_argument("--queries_per_task", type=int, default=8)
    ap.add_argument("--seed", type=int, default=195)
    ap.add_argument("--dump_npz", default="")
    a = ap.parse_args()

    model, predict, cfg, EV, benchmark, res = build(a.suite, a.seed)
    print(f"[build] ok; suite={a.suite} setting={a.setting}", flush=True)

    records = rollout_bf16(predict, benchmark, res, a.suite, a.seed, a.n_tasks, a.queries_per_task)
    print(f"[record] {len(records)} bf16 queries on REAL observations", flush=True)
    if not records:
        print("FASTWAM_L1_FAIL no records captured", flush=True)
        return

    tag, nq = fastwam_quant.apply_quant(model, a.setting)
    print(f"[quant] {tag} ({nq} linears)", flush=True)
    torch.cuda.empty_cache()

    qouts = [] if a.dump_npz else None
    d = replay(predict, records, collect=qouts)
    if a.dump_npz:
        np.savez(a.dump_npz,
                 ref=np.stack([np.asarray(r[3], dtype=np.float32) for r in records]),
                 q=np.stack([np.asarray(o, dtype=np.float32) for o in qouts]))
        print(f"FASTWAM_DUMP_SAVED {a.dump_npz} n={len(qouts)}", flush=True)
    mean, mx, p95 = float(d.mean()), float(d.max()), float(np.percentile(d, 95))
    print(f"FASTWAM_L1_RESULT setting={a.setting} suite={a.suite} n_queries={len(records)} "
          f"n_rows={d.shape[0]} mean={mean:.6f} p95={p95:.6f} max={mx:.6f}", flush=True)
    print("FASTWAM_L1_DONE", flush=True)


if __name__ == "__main__":
    main()
