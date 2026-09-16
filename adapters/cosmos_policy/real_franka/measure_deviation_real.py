"""Offline action deviation on real robot logs (Sec. V-E).

Runs the fine-tuned policy on logged real observations at bf16 and at a candidate
quantization configuration, with the same seed, and reports the mean deviation of the
three translational action components in millimetres. No robot and no simulator.

    QUANT_MODE=weightonly QUANT_WBITS=2 QUANT_METHOD=rtn_group QUANT_GROUP=64 \
      python real_franka/measure_deviation_real.py --task cup --tag W2-g64 --ckpt <ckpt> --data-root <dir>
"""

import argparse
import json
import os
import pickle

import cv2
import h5py
import numpy as np

TASKS = {
    "cup": dict(
        data="Franka-Cup",
        h5="Franka-Cup/franka_cup/pick_up_the_paper_cup_and_place_it_on_the_plate_demo.hdf5",
        task="pick up the paper cup and place it on the plate",
        cfg="cosmos_predict2_2b_480p_franka_cup_60demos__inference_only",
    ),
    "cubes": dict(
        data="Franka-CubesB",
        h5="Franka-CubesB/franka_t2/pick_up_the_red_cube_demo.hdf5",
        task="pick up the red cube",
        cfg="cosmos_predict2_2b_480p_franka_cubesB_pnoise__inference_only",
    ),  # 40 demos per colour: keep --episodes below 40
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", choices=list(TASKS), default="cup")
    ap.add_argument("--tag", default=os.environ.get("QUANT_MODE", "bf16"))
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 10, 20, 30, 38])
    ap.add_argument("--frames-per-ep", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/robot_deviation.json")
    ap.add_argument("--data-root", default=os.environ.get("FRANKA_DATA_ROOT", "data"),
                    help="directory containing the converted demonstration datasets")
    args = ap.parse_args()
    T = dict(TASKS[args.task])
    T["data"] = os.path.join(args.data_root, T["data"])
    T["h5"] = os.path.join(args.data_root, T["h5"])

    from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig
    from cosmos_policy.experiments.robot.cosmos_utils import get_action
    from cosmos_policy._src.predict2.utils.model_loader import load_model_from_checkpoint

    cfg = PolicyEvalConfig(
        suite="libero", config=T["cfg"], ckpt_path=args.ckpt,
        dataset_stats_path=f"{T['data']}/dataset_statistics.json",
        flip_images=False, use_wrist_image=True, use_third_person_image=True, use_proprio=True,
        normalize_proprio=True, unnormalize_actions=True, trained_with_image_aug=True,
        use_jpeg_compression=True, chunk_size=16, num_open_loop_steps=16,
        num_denoising_steps_action=5, deterministic=True, seed=args.seed,
    )
    stats = {k: np.array(v) for k, v in json.load(open(cfg.dataset_stats_path)).items()}
    emb = pickle.load(open(f"{T['data']}/t5_embeddings.pkl", "rb"))[T["task"]].float().numpy()

    # Collect the observations once; both arms see byte-identical inputs.
    obs_list = []
    with h5py.File(T["h5"], "r") as f:
        rng = np.random.default_rng(args.seed)
        for ep in args.episodes:
            k = f"data/demo_{ep}"
            if k not in f:
                continue
            d = f[k]; n = len(d["actions"])
            for t in sorted(rng.choice(np.arange(4, n - 17), size=min(args.frames_per_ep, n - 21), replace=False)):
                dec = lambda key: cv2.cvtColor(cv2.imdecode(np.frombuffer(d[f"obs/{key}"][t], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                obs_list.append((dict(primary_image=dec("agentview_rgb_jpeg"), wrist_image=dec("eye_in_hand_rgb_jpeg"),
                                      proprio=np.asarray(d["robot_states"][t], np.float32)), np.asarray(d["actions"][t:t + 16])))

    def run(quantize):
        model, _ = load_model_from_checkpoint(experiment_name=cfg.config, s3_checkpoint_dir=args.ckpt,
                                              config_file=cfg.config_file, load_ema_to_reg=False)
        model.eval().cuda()
        tag = "bf16"
        if quantize:
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "quant"))
            from quant_apply import apply_quant_from_env

            tag = apply_quant_from_env(model)
        acts = [np.asarray(get_action(cfg, model, stats, o, emb, seed=cfg.seed)["actions"])[:16] for o, _ in obs_list]
        del model
        import torch

        torch.cuda.empty_cache()
        return tag, acts

    _, ref = run(False)
    tag, cand = run(True)
    d = np.array([np.abs(a[:, :3] - b[:, :3]).mean() for a, b in zip(ref, cand)]) * 1000
    rot = np.array([np.abs(a[:, 3:6] - b[:, 3:6]).mean() for a, b in zip(ref, cand)]) * 180 / np.pi
    grip = np.mean([np.mean((a[:, 6] >= 0.5) == (b[:, 6] >= 0.5)) for a, b in zip(ref, cand)])
    gt = np.array([np.abs(a[: len(g), :3] - g[:, :3]).mean() for a, g in zip(cand, [g for _, g in obs_list])]) * 1000
    rec = dict(task=args.task, ckpt=os.path.basename(args.ckpt), config=args.tag, quant_tag=tag,
               n_frames=len(ref), delta_bar_mm=round(float(d.mean()), 2), delta_p90_mm=round(float(np.percentile(d, 90)), 2),
               rot_deg=round(float(rot.mean()), 3), gripper_agreement=round(float(grip), 3),
               action_error_vs_demo_mm=round(float(gt.mean()), 2),
               env={k: os.environ.get(k, "") for k in ("QUANT_MODE", "QUANT_WBITS", "QUANT_METHOD", "QUANT_GROUP")})
    print(json.dumps(rec, indent=2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    all_rec = json.load(open(args.out)) if os.path.exists(args.out) else []
    all_rec.append(rec); json.dump(all_rec, open(args.out, "w"), indent=2)
    print(f"appended -> {args.out}")


if __name__ == "__main__":
    main()
