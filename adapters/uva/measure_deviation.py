"""Offline action deviation (Eq. 2 of the paper) for UVA on real LIBERO observations.

1. Drive LIBERO rollouts with the unquantized policy through UVA's own environment runner,
   recording every predict_action call: the observation dict, the RNG state, and the action.
2. Apply the quantizer.
3. Replay the recorded observations with the RNG restored, so the two action chunks differ
   only through the quantizer, and report the mean (and p95/max) absolute deviation.

Actions are compared in UVA's returned (unnormalized) action space. The held-out
measurements in the paper use the defaults below (64 queries).

    QUANT_MODE is not used here; pass --quant_mode, e.g.
    python measure_deviation.py --quant_mode hqq_real  (with QUANT_WBITS / QUANT_GROUP set)
"""
import argparse
import os
import sys

UVA_REPO = os.environ.get("UVA_REPO", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, UVA_REPO)
sys.path.insert(0, os.environ.get("PREDE_QUANT_DIR", os.path.join(UVA_REPO, "quant")))
os.chdir(UVA_REPO)

import glob  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import dill  # noqa: E402
import hydra  # noqa: E402
from omegaconf import open_dict  # noqa: E402


class Recorder:
    """Wraps policy.predict_action, recording (obs, kwargs, RNG, reference action)."""

    def __init__(self, fn):
        self.fn = fn
        self.records = []
        self.recording = True

    def __call__(self, obs_dict, **kw):
        if not self.recording:
            return self.fn(obs_dict, **kw)
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
        stored = {k: (v.detach().clone().cpu() if torch.is_tensor(v) else v)
                  for k, v in obs_dict.items()}
        out = self.fn(obs_dict, **kw)
        self.records.append((stored, dict(kw), rng,
                             out["action"].detach().float().cpu().numpy()))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/libero10.ckpt")
    ap.add_argument("--quant_mode", default="w4a4_svdq")
    ap.add_argument("--n_tasks", type=int, default=3)
    ap.add_argument("--n_test", type=int, default=2)
    ap.add_argument("--max_records", type=int, default=64)
    ap.add_argument("--seed", type=int, default=195)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    payload = torch.load(open(a.ckpt, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    with open_dict(cfg):
        cfg.output_dir = os.path.join(__import__("tempfile").gettempdir(), "uva_deviation_out")
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "media"), exist_ok=True)
    cls = hydra.utils.get_class(cfg.model._target_)
    ws = cls(cfg, output_dir=cfg.output_dir)
    ws.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = ws.model
    policy.eval().cuda()
    print(f"[build] policy loaded from {a.ckpt}", flush=True)

    # ---------- 1. record on REAL rollouts ----------
    rec = Recorder(policy.predict_action)
    policy.predict_action = rec
    files = sorted(glob.glob(cfg.task.dataset.dataset_path + "/*hdf5"))[: a.n_tasks]
    print(f"[record] {len(files)} task(s), n_test={a.n_test} each", flush=True)
    for i, f in enumerate(files):
        if len(rec.records) >= a.max_records:
            break
        runner = hydra.utils.instantiate(cfg.task.env_runner, task_dir=f,
                                         output_dir=cfg.output_dir,
                                         n_train=0, n_train_vis=0,
                                         n_test=a.n_test, n_test_vis=0)
        try:
            runner.run(policy)
        finally:
            try:
                runner.env.close()
            except Exception:  # noqa: BLE001
                pass
            del runner
        print(f"  [task {i}] records so far: {len(rec.records)}", flush=True)
    rec.recording = False
    policy.predict_action = rec.fn
    n = min(len(rec.records), a.max_records)
    print(f"[record] captured {len(rec.records)} real-observation queries; using {n}", flush=True)
    if n == 0:
        print("UVA_L1_FAIL no records captured", flush=True)
        return

    # ---------- 2. quantize ----------
    os.environ["QUANT_MODE"] = a.quant_mode
    from uva_quant import apply_quant_from_env
    tag = apply_quant_from_env(policy)
    torch.cuda.empty_cache()
    print(f"[quant] {tag}", flush=True)

    # ---------- 3. replay identical inputs ----------
    diffs = []
    refs_all, outs_all = [], []
    for i, (obs, kw, (rng_cpu, rng_cuda), ref) in enumerate(rec.records[:n]):
        torch.set_rng_state(rng_cpu)
        torch.cuda.set_rng_state(rng_cuda)
        live = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in obs.items()}
        with torch.no_grad():
            out = policy.predict_action(live, **kw)["action"].detach().float().cpu().numpy()
        d = np.abs(out - ref)
        refs_all.append(np.asarray(ref, dtype=np.float64).reshape(-1, d.shape[-1]))
        outs_all.append(out.astype(np.float64).reshape(-1, d.shape[-1]))
        diffs.append(d.reshape(-1, d.shape[-1]))
        if i < 5 or i % 10 == 0:
            print(f"  [replay {i:02d}] mean|d|={d.mean():.6f} max|d|={d.max():.6f}", flush=True)
    D = np.concatenate(diffs, axis=0)
    _dump = os.environ.get("UVA_DUMP_NPZ", "")
    if _dump:
        _T = min(x.shape[0] for x in refs_all)
        np.savez(_dump, ref=np.stack([x[:_T] for x in refs_all]), q=np.stack([x[:_T] for x in outs_all]))
        print(f"[dump] {_dump} n={len(refs_all)} T={_T}", flush=True)
    print(f"UVA_L1_RESULT mode={a.quant_mode} n_queries={n} n_rows={D.shape[0]} "
          f"mean={D.mean():.6f} p95={np.percentile(D, 95):.6f} max={D.max():.6f}", flush=True)
    print("UVA_L1_DONE", flush=True)


if __name__ == "__main__":
    main()
