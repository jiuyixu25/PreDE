"""
PushT eval entry with the same quant hook + seed-batching scheme as eval_sim_seq.py.

The official UVA PushT protocol is the ckpt cfg itself: PushTImageRunner, n_test=50,
test_start_seed=100000 (env i gets seed test_start_seed + i). We reproduce the EXACT
official seed set in <=N-env batches via --n_test/--test_start_seed offsets
(scheduling change only, protocol unchanged), aggregating equal-weight per-env scores.

Usage:
  python eval_pusht.py -c checkpoints/pusht.ckpt -o checkpoints/pusht_bf16_q0 \
      --n_test 10 --test_start_seed 100000
"""
import sys

sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)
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
@click.option("--n_train", default=0, type=int, help="override env_runner.n_train (default 0: test envs only)")
@click.option("--n_test", default=-1, type=int, help="override env_runner.n_test (-1 = keep cfg)")
@click.option("--test_start_seed", default=-1, type=int,
              help="override env_runner.test_start_seed (-1 = keep cfg; use offsets for batched evals)")
def main(checkpoint, output_dir, device, n_train, n_test, test_start_seed):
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
        if _os.environ.get("UVA_NO_VIS", "0") == "1":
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

    import os as _os
    if (_os.environ.get("QUANT_MODE", "").lower() not in ("", "bf16", "weightonly")
            or float(_os.environ.get("UVA_NOISE_DELTA", "0") or 0) > 0):  # X4: noise hook must fire on bf16 too (v1-noop fix, mirrors eval_sim_seq)
        from uva_quant import apply_quant_from_env
        apply_quant_from_env(policy)

    assert "pusht" in cfg.task.name, "this entry supports the pusht task family"
    print(f"[pusht-eval] n_train={cfg.task.env_runner.n_train} n_test={cfg.task.env_runner.n_test} "
          f"test_start_seed={cfg.task.env_runner.test_start_seed}", flush=True)

    env_runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=output_dir)
    step_log = env_runner.run(policy)
    print("FINAL test/mean_score:", step_log.get("test/mean_score"))

    json_log = {}
    for key, value in step_log.items():
        json_log[key] = value._path if isinstance(value, wandb.sdk.data_types.video.Video) else value
    out = pathlib.Path(output_dir) / ("eval_log_" + pathlib.Path(checkpoint).name + ".json")
    out.write_text(json.dumps(json_log, indent=2, default=str))
    print("Saved log to", out)


if __name__ == "__main__":
    main()
