"""Policy inference server for the Franka Cosmos Policy fine-tunes (runs on the GPU machine).

The robot machine POSTs an observation to /act and gets back an action chunk.
Franka uses the same latent layout as LIBERO (1 wrist + 1 third-person + proprio),
so we reuse suite="libero" and only swap the dataset stats / T5 embeddings.

Usage (on the GPU machine):
    .venv/bin/python -m real_franka.deploy_franka \
        --ckpt checkpoints/franka_cup.pt \
        --port 8777

Quantized A/B (the whole point): set the same env vars the quant harness uses, e.g.
    QUANT_MODE=w8a8 .venv/bin/python -m real_franka.deploy_franka --ckpt ... --quant w8a8
Everything else about the run stays byte-identical, so bf16-vs-quantized differences
come only from the weights.
"""

import argparse
import base64
import io
import json
import os
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse

DATA = os.environ.get("FRANKA_DATA", "data/Franka-Cup")
TASK = "pick up the paper cup and place it on the plate"


def build_cfg(args):
    from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig

    return PolicyEvalConfig(
        suite="libero",
        config=args.config,
        ckpt_path=args.ckpt,
        dataset_stats_path=f"{DATA}/dataset_statistics.json",
        flip_images=False,  # real cameras are upright; True is a mujoco-ism
        use_wrist_image=True,
        use_third_person_image=True,
        use_proprio=True,
        normalize_proprio=True,
        unnormalize_actions=True,
        trained_with_image_aug=True,
        use_jpeg_compression=True,  # training data was stored as JPEG
        chunk_size=args.chunk_size,
        num_open_loop_steps=args.chunk_size,
        num_denoising_steps_action=args.denoising_steps,
        deterministic=True,
        seed=args.seed,
    )


def main():
    global DATA, TASK
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--config", default="cosmos_predict2_2b_480p_franka_cup_60demos__inference_only",
                    help="inference experiment config (the cube policy uses ..._franka_cubesB_pnoise__inference_only)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--denoising-steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quant", default="", help="quantization tag, recorded in /info for the A/B log")
    ap.add_argument("--task", default=TASK, help="instruction text (must exist in the dataset's t5_embeddings.pkl)")
    ap.add_argument("--data", default=DATA, help="dataset dir with dataset_statistics.json + t5_embeddings.pkl")
    args = ap.parse_args()

    from cosmos_policy.experiments.robot.cosmos_utils import get_action
    from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint

    DATA, TASK = args.data, args.task
    cfg = build_cfg(args)
    with open(cfg.dataset_stats_path) as f:
        dataset_stats = {k: np.array(v) for k, v in json.load(f).items()}
    import pickle

    with open(f"{DATA}/t5_embeddings.pkl", "rb") as f:
        embs = pickle.load(f)
    if TASK not in embs:
        raise SystemExit(f"instruction not in t5_embeddings.pkl: {TASK!r}; available: {list(embs)}")
    text_emb = embs[TASK].float().numpy()
    # Per-query instruction override (cube color task): any instruction in the dataset's pkl is accepted.
    emb_by_task = {k: v.float().numpy() for k, v in embs.items()}
    print(f"[task] {TASK!r}  (+{len(emb_by_task) - 1} other instructions available per query)")

    print(f"Loading checkpoint: {args.ckpt}")
    model, _ = load_model_from_checkpoint(
        experiment_name=cfg.config,
        s3_checkpoint_dir=args.ckpt,
        config_file=cfg.config_file,
        load_ema_to_reg=False,
    )
    model.eval().cuda()

    if args.quant:
        # Same entry point the offline quantization harness uses, so the A/B arms
        # differ only in the weights they load.
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quant"))  # sibling imports inside quant/
        from quant_apply import apply_quant_from_env

        tag = apply_quant_from_env(model)
        print(f"[QUANT] {tag}", flush=True)
        print(f"Quantization applied: {args.quant}")

    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    vram = {
        "weights_gb": round(torch.cuda.memory_allocated() / 2**30, 3),
        "reserved_after_load_gb": round(torch.cuda.memory_reserved() / 2**30, 3),
    }
    print(f"[vram] weights {vram['weights_gb']:.2f} GB, reserved {vram['reserved_after_load_gb']:.2f} GB", flush=True)

    app = FastAPI()
    stats = {"queries": 0, "total_time": 0.0, "times": []}

    @app.post("/act")
    def act(payload: dict):
        try:
            # Images arrive as base64 JPEG (small, and the same codec the demos were
            # stored in); raw nested lists are also accepted for debugging.
            def decode(v):
                if isinstance(v, str):
                    from PIL import Image

                    return np.array(Image.open(io.BytesIO(base64.b64decode(v))), dtype=np.uint8)
                return np.array(v, dtype=np.uint8)

            obs = {
                "primary_image": decode(payload["primary_image"]),
                "wrist_image": decode(payload["wrist_image"]),
                "proprio": np.array(payload["proprio"], dtype=np.float32),
            }
            t0 = time.time()
            task = payload.get("task") or TASK
            if task not in emb_by_task:
                return JSONResponse({"error": f"unknown instruction {task!r}; have {list(emb_by_task)}"}, status_code=400)
            out = get_action(cfg, model, dataset_stats, obs, emb_by_task[task], seed=cfg.seed)
            dt = time.time() - t0
            stats["queries"] += 1
            stats["total_time"] += dt
            stats["times"].append(round(dt, 4))
            actions = np.asarray(out["actions"])[: cfg.chunk_size]
            print(f"query {stats['queries']}: {dt:.3f}s  a[0]={np.round(actions[0], 3)}")
            return JSONResponse({"actions": actions.tolist(), "query_time": dt})
        except Exception:
            import traceback

            traceback.print_exc()
            return JSONResponse({"error": traceback.format_exc()}, status_code=500)

    @app.get("/info")
    def info():
        n = max(stats["queries"], 1)
        t = np.array(stats["times"]) if stats["times"] else np.array([0.0])
        return {
            "median_query_time": round(float(np.median(t)), 4),
            "p90_query_time": round(float(np.percentile(t, 90)), 4),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 3),
            **vram,
            "ckpt": args.ckpt,
            "task": TASK,
            "quant": args.quant or "bf16",
            "quant_mode_env": __import__("os").environ.get("QUANT_MODE", ""),
            "chunk_size": cfg.chunk_size,
            "denoising_steps": cfg.num_denoising_steps_action,
            "seed": cfg.seed,
            "queries": stats["queries"],
            "mean_query_time": stats["total_time"] / n,
        }

    print(f"Serving on {args.host}:{args.port}  (POST /act, GET /info)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
