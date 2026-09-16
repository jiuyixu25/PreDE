"""
Sequential-runner variant of eval_sim.py for memory-limited machines.

The stock eval (load_env_runner) instantiates ALL 10 LIBERO task runners upfront; each runner
spawns its (n_train+n_test) robosuite/EGL env subprocesses in __init__, so 10x4 = 40 envs live
simultaneously (~28GB RAM) -> OOM-killed workers -> BrokenPipeError -> test_mean_score NaN.

This entry builds ONE task runner at a time (4 envs alive, ~3GB), runs it, tears it down,
then moves to the next task. Protocol (n_train/n_test per task, seeds, aggregation) is unchanged.

Usage:
  python eval_sim_seq.py -c checkpoints/libero10.ckpt -o checkpoints/libero10_eval_seq \
      [--n_train 1 --n_test 3]   # override per-task env counts (default: use ckpt cfg)
"""
import sys

sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)
import gc
import glob
import json
import pathlib
import random

import click
import dill
import hydra
import numpy as np
import torch
import wandb
from omegaconf import open_dict

from unified_video_action.workspace.base_workspace import BaseWorkspace


@click.command()
@click.option("-c", "--checkpoint", required=True)
@click.option("-o", "--output_dir", required=True)
@click.option("-d", "--device", default="cuda:0")
@click.option("--n_train", default=-1, type=int, help="override env_runner.n_train (-1 = keep cfg)")
@click.option("--n_test", default=-1, type=int, help="override env_runner.n_test (-1 = keep cfg)")
@click.option("--max_tasks", default=-1, type=int, help="only run first K tasks (-1 = all)")
@click.option("--test_start_seed", default=-1, type=int,
              help="override env_runner.test_start_seed (-1 = keep cfg; use offsets for multi-round evals)")
def main(checkpoint, output_dir, device, n_train, n_test, max_tasks, test_start_seed):
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    payload = torch.load(open(checkpoint, "rb"), pickle_module=dill)
    cfg = payload["cfg"]

    seed = cfg.training.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    with open_dict(cfg):
        cfg.output_dir = output_dir
        if n_train >= 0:
            cfg.task.env_runner.n_train = n_train
            cfg.task.env_runner.n_train_vis = min(int(cfg.task.env_runner.n_train_vis), n_train)
        if n_test >= 0:
            cfg.task.env_runner.n_test = n_test
            cfg.task.env_runner.n_test_vis = min(int(cfg.task.env_runner.n_test_vis), n_test)
        import os as _os
        if _os.environ.get("UVA_NO_VIS", "0") == "1":   # disable video recording (score-neutral)
            cfg.task.env_runner.n_test_vis = 0
            cfg.task.env_runner.n_train_vis = 0
        if test_start_seed >= 0:
            cfg.task.env_runner.test_start_seed = test_start_seed

    cls = hydra.utils.get_class(cfg.model._target_)
    workspace: BaseWorkspace = cls(cfg, output_dir=output_dir)
    print("Loaded checkpoint from %s" % checkpoint)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)

    policy = workspace.ema_model
    policy.to(device)
    policy.eval()

    # optional quantization injection (QUANT_MODE env; see uva_quant.py)
    import os as _os
    _need_hook = (
        _os.environ.get("QUANT_MODE", "").lower() not in ("", "bf16", "weightonly")
        or float(_os.environ.get("UVA_NOISE_DELTA", "0") or 0) > 0
        or _os.environ.get("UVA_HEAD_STEPS", "")
    )
    if _need_hook:
        from uva_quant import apply_quant_from_env
        apply_quant_from_env(policy)

    assert "libero" in cfg.task.name, "sequential entry currently supports the libero task family"
    hdf5_files = sorted(glob.glob(cfg.task.dataset.dataset_path + "/*hdf5"))
    if max_tasks > 0:
        hdf5_files = hdf5_files[:max_tasks]
    print(f"[seq-eval] {len(hdf5_files)} tasks | per-task n_train={cfg.task.env_runner.n_train} "
          f"n_test={cfg.task.env_runner.n_test}")

    step_log = {}
    for i, file in enumerate(hdf5_files):
        print(f"[seq-eval] ({i + 1}/{len(hdf5_files)}) building runner for {file}", flush=True)
        env_runner = hydra.utils.instantiate(cfg.task.env_runner, task_dir=file, output_dir=output_dir)
        runner_log = env_runner.run(policy)
        step_log.update(runner_log)
        scores = {k: v for k, v in runner_log.items() if "_mean_score" in k}
        print(f"[seq-eval] ({i + 1}/{len(hdf5_files)}) done: {scores}", flush=True)
        # tear down this task's env subprocesses before building the next runner
        try:
            env_runner.env.close()
        except Exception:
            pass
        del env_runner
        gc.collect()

    all_test = {k: v for k, v in step_log.items() if "test/" in k and "_mean_score" in k}
    all_train = {k: v for k, v in step_log.items() if "train/" in k and "_mean_score" in k}
    step_log["test_mean_score"] = float(np.mean(list(all_test.values()))) if all_test else float("nan")
    step_log["train_mean_score"] = float(np.mean(list(all_train.values()))) if all_train else float("nan")
    print("FINAL test_mean_score:", step_log["test_mean_score"])
    print("FINAL train_mean_score:", step_log["train_mean_score"])

    json_log = {}
    for key, value in step_log.items():
        json_log[key] = value._path if isinstance(value, wandb.sdk.data_types.video.Video) else value
    out = pathlib.Path(output_dir) / ("eval_log_" + pathlib.Path(checkpoint).name + ".json")
    out.write_text(json.dumps(json_log, indent=2, default=str))
    print("Saved log to", out)


if __name__ == "__main__":
    main()
