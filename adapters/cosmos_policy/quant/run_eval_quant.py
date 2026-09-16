"""
Run the OFFICIAL LIBERO closed-loop evaluation with weight-only fake-quantization
injected into the DiT — without modifying the official eval script.

Mechanism: the official `run_libero_eval.eval_libero()` (a @draccus.wrap CLI entry)
calls `get_model(cfg)` via its module global. We rebind that global to a wrapper that
loads the bf16 model normally, then applies per-output-channel RTN weight-only quant
to exactly the 280 DiT matrices (same selector + quantizer as the offline Step 0).

Bit-width is passed via the QUANT_WBITS env var (16 = no quantization = official bf16).
All other behavior (sampling, seeds, env, success detection) is the official code path.

Usage (see quant/run_eval_quant.sh for the full official flag set):
    QUANT_WBITS=4 .venv/bin/python quant/run_eval_quant.py --config ... --task_suite_name libero_10 ...
"""
import os
import sys

REPO = os.environ.get("COSMOS_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)
sys.path.insert(0, os.path.join(REPO, "quant"))

import cosmos_policy.experiments.robot.libero.run_libero_eval as R
from fakequant import select_dit_linear_weights, WeightOnlyFakeQuantizer

_QUANT_WBITS = int(os.environ.get("QUANT_WBITS", "16"))
# QUANT_MODE: "weightonly" (fake-quant, uses QUANT_WBITS) or "w8a8" (real fused INT8 W8A8 kernel).
_QUANT_MODE = os.environ.get("QUANT_MODE", "weightonly").lower()
# weight-only method: "rtn_perchannel" | "rtn_group" | "hqq"  (+ QUANT_GROUP group size)
_QUANT_METHOD = os.environ.get("QUANT_METHOD", "rtn_perchannel")
_QUANT_GROUP = int(os.environ.get("QUANT_GROUP", "128"))
_orig_get_model = R.get_model


def _apply_w8a8(model):
    """Swap the 280 DiT linears -> Int8ViditqLinear (real fused w8a8 kernel, fused act-quant)."""
    from int8_viditq_linear import Int8ViditqLinear
    selected, _ = select_dit_linear_weights(model)
    mods = sorted({n[: -len(".weight")] for n in selected})
    assert len(mods) == 280, f"[QUANT] GATE FAILED: expected 280 DiT linears, got {len(mods)}"
    for mn in mods:
        parent = model.get_submodule(mn.rsplit(".", 1)[0])
        child = mn.rsplit(".", 1)[1]
        setattr(parent, child, Int8ViditqLinear(getattr(parent, child)))
    print(f"[QUANT] REAL fused W8A8 (ViDiT-Q INT8 kernel + fused act-quant) applied to "
          f"{len(mods)} DiT linears; adaLN/embed/final kept bf16.", flush=True)


def _apply_w4a8(model):
    """Swap the 280 DiT linears -> Int4A8ViditqLinear (QServe W4A8: 4-bit weight + INT8 act).
    Any layer with N or K not %32 (packing constraint) falls back to W8A8."""
    from int4a8_viditq_linear import Int4A8ViditqLinear
    from int8_viditq_linear import Int8ViditqLinear
    selected, _ = select_dit_linear_weights(model)
    mods = sorted({n[: -len(".weight")] for n in selected})
    assert len(mods) == 280, f"[QUANT] GATE FAILED: expected 280 DiT linears, got {len(mods)}"
    n4 = n8 = 0
    for mn in mods:
        par = model.get_submodule(mn.rsplit(".", 1)[0]); ch = mn.rsplit(".", 1)[1]
        lin = getattr(par, ch); N, K = lin.weight.shape
        if N % 32 == 0 and K % 32 == 0:
            setattr(par, ch, Int4A8ViditqLinear(lin)); n4 += 1
        else:
            setattr(par, ch, Int8ViditqLinear(lin)); n8 += 1
    import torch; torch.cuda.empty_cache()
    print(f"[QUANT] W4A8 (QServe): {n4} linears -> Int4A8ViditqLinear (4-bit wt), "
          f"{n8} -> W8A8 fallback (non-%32); adaLN/embed/final bf16.", flush=True)


def _apply_w4a8_pg(model):
    """Swap the 280 DiT linears -> per-group W4A8 (QServe two-level, our sm_120 kernel).
    Any layer not satisfying N%32==0 & K%128==0 falls back to W8A8."""
    from int4a8_pergroup_viditq_linear import Int4A8PerGroupViditqLinear
    from int8_viditq_linear import Int8ViditqLinear
    selected, _ = select_dit_linear_weights(model)
    mods = sorted({n[: -len(".weight")] for n in selected})
    assert len(mods) == 280, f"[QUANT] GATE FAILED: expected 280 DiT linears, got {len(mods)}"
    ng = n8 = 0
    for mn in mods:
        par = model.get_submodule(mn.rsplit(".", 1)[0]); ch = mn.rsplit(".", 1)[1]
        lin = getattr(par, ch); N, K = lin.weight.shape
        if N % 32 == 0 and K % 128 == 0:
            setattr(par, ch, Int4A8PerGroupViditqLinear(lin)); ng += 1
        else:
            setattr(par, ch, Int8ViditqLinear(lin)); n8 += 1
    import torch; torch.cuda.empty_cache()
    print(f"[QUANT] per-group W4A8 (QServe two-level): {ng} -> Int4A8PerGroupViditqLinear (4-bit wt), "
          f"{n8} -> W8A8 fallback; adaLN/embed/final bf16.", flush=True)


def _apply_w4a4_svdq(model):
    """Swap the 280 DiT linears -> W4A4 SVDQuant (NVFP4 + rank-32 low-rank, Nunchaku kernel)."""
    from int4a4_svdq_linear import Int4A4SVDQLinear
    selected, _ = select_dit_linear_weights(model)
    mods = sorted({n[: -len(".weight")] for n in selected})
    assert len(mods) == 280, f"[QUANT] GATE FAILED: expected 280 DiT linears, got {len(mods)}"
    for mn in mods:
        par = model.get_submodule(mn.rsplit(".", 1)[0]); ch = mn.rsplit(".", 1)[1]
        setattr(par, ch, Int4A4SVDQLinear(getattr(par, ch)))
    import torch; torch.cuda.empty_cache()
    print(f"[QUANT] W4A4 SVDQuant (NVFP4 + svd32 low-rank, Nunchaku sm_120 kernel) applied to "
          f"{len(mods)} DiT linears; adaLN/embed/final bf16.", flush=True)


def _apply_hqq_real(model):
    """Swap the 280 DiT linears -> REAL HQQLinear (packed low-bit storage, del_orig frees bf16).
    This ACTUALLY reduces VRAM (unlike fake-quant). PyTorch backend: dequant-in-torch (portable,
    no custom kernel), so it saves memory but does not accelerate."""
    import torch
    from hqq.core.quantize import HQQLinear, BaseQuantizeConfig, HQQBackend
    HQQLinear.set_backend(HQQBackend.PYTORCH)
    selected, _ = select_dit_linear_weights(model)
    mods = sorted({n[: -len(".weight")] for n in selected})
    assert len(mods) == 280, f"[QUANT] GATE FAILED: expected 280 DiT linears, got {len(mods)}"
    nbits = _QUANT_WBITS if 2 <= _QUANT_WBITS < 16 else 3
    qcfg = BaseQuantizeConfig(nbits=nbits, group_size=_QUANT_GROUP,
                              quant_zero=False, quant_scale=False, axis=1)
    for mn in mods:
        par = model.get_submodule(mn.rsplit(".", 1)[0]); ch = mn.rsplit(".", 1)[1]
        setattr(par, ch, HQQLinear(getattr(par, ch), qcfg, compute_dtype=torch.bfloat16,
                                   device="cuda", del_orig=True))
    torch.cuda.empty_cache()
    print(f"[QUANT] REAL HQQLinear W{nbits} group={_QUANT_GROUP} (packed storage, real VRAM saving) "
          f"on {len(mods)} DiT linears; adaLN/embed/final kept bf16.", flush=True)


def _maybe_compile_encode(model):
    if os.environ.get("QUANT_COMPILE_ENCODE", "0") == "1":
        import torch, torch._dynamo
        torch._dynamo.config.suppress_errors = True
        model.encode = torch.compile(model.encode, dynamic=False)
        print("[QUANT] deployment fast-path: torch.compile(model.encode) [VAE encode].", flush=True)


def _quantized_get_model(cfg):
    model, config = _orig_get_model(cfg)
    if _QUANT_MODE == "w8a8":
        _apply_w8a8(model)
        _maybe_compile_encode(model)
    elif _QUANT_MODE == "w4a8":
        _apply_w4a8(model)
    elif _QUANT_MODE == "w4a8_pg":
        _apply_w4a8_pg(model)
    elif _QUANT_MODE == "w4a4_svdq":
        _apply_w4a4_svdq(model)
    elif _QUANT_MODE == "hqq_real":
        _apply_hqq_real(model)
    elif 2 <= _QUANT_WBITS < 16:
        selected, _ = select_dit_linear_weights(model)
        assert len(selected) == 280, (
            f"[QUANT] GATE FAILED: expected 280 DiT weight matrices, got {len(selected)} "
            f"— scope is wrong, refusing to run.")
        WeightOnlyFakeQuantizer(model, selected, method=_QUANT_METHOD,
                                group_size=_QUANT_GROUP).set_bits(_QUANT_WBITS)
        gtag = f" group={_QUANT_GROUP}" if _QUANT_METHOD != "rtn_perchannel" else ""
        print(f"[QUANT] weight-only W{_QUANT_WBITS} method={_QUANT_METHOD}{gtag} applied to "
              f"{len(selected)} DiT matrices; adaLN/embed/final kept bf16.", flush=True)
    elif _QUANT_WBITS == 16:
        print("[QUANT] W16 = bf16 reference (no quantization).", flush=True)
    else:
        raise ValueError(f"QUANT_WBITS must be in [2,15] or 16, got {_QUANT_WBITS}")
    return model, config


# Rebind the name that eval_libero() looks up at call time (line 837 of the official file).
R.get_model = _quantized_get_model

# Deployment fast-path: force get_action to skip the future-image VAE decode (the 651 ms that is
# NOT needed for the action — the action is bit-identical with/without it). The eval reads
# future_image_predictions/value_prediction unconditionally (run_libero_eval L509/L562) but with
# future off get_action omits them, so we inject dummies. Safe ONLY for the base policy
# (num_queries=1: value is not used for action selection; future images only feed the no-op'd
# video saver). This is what makes the closed-loop run at the 1.90x deployment config.
if os.environ.get("QUANT_SKIP_FUTURE", "0") == "1":
    _orig_get_action = R.get_action

    from collections import defaultdict

    def _get_action_fastpath(*args, **kwargs):
        kwargs["generate_future_state_and_value_in_parallel"] = False
        rd = _orig_get_action(*args, **kwargs)
        if isinstance(rd, dict):
            # future images only feed the (no-op'd) video saver; the eval reads
            # x["future_image"]/["future_wrist_image"] on each dict (run_libero_eval L631/729/732).
            # A defaultdict->None satisfies every future_* access and the `is not None` guards.
            rd.setdefault("future_image_predictions", defaultdict(lambda: None))
            rd.setdefault("value_prediction", 0.0)
        return rd

    R.get_action = _get_action_fastpath
    print("[QUANT] deployment fast-path: skip future-image VAE decode (action-identical, num_queries=1 only).",
          flush=True)

# Synthetic action-noise injection for the delta-sweep (theory dose-response curve).
# QUANT_NOISE_DELTA=<x>: add iid Gaussian noise to the executed actions, calibrated so
# E|noise| per element = x — the same mean-|L1| scale as eval_offline.py's deviation metric.
_NOISE_DELTA = float(os.environ.get("QUANT_NOISE_DELTA", "0"))
if _NOISE_DELTA > 0:
    import numpy as _np
    import torch as _torch
    _SIGMA = _NOISE_DELTA * float(_np.sqrt(_np.pi / 2.0))
    _orig_get_action_nz = R.get_action

    def _get_action_noise(*args, **kwargs):
        rd = _orig_get_action_nz(*args, **kwargs)
        a = rd["actions"]
        if isinstance(a, _torch.Tensor):
            rd["actions"] = a + (_SIGMA * _torch.randn_like(a.float())).to(a.dtype)
        else:
            arr = _np.asarray(a)
            rd["actions"] = arr + _np.random.normal(0.0, _SIGMA, size=arr.shape).astype(arr.dtype)
        return rd

    R.get_action = _get_action_noise
    print(f"[QUANT] delta-sweep noise: E|noise|={_NOISE_DELTA} (sigma={_SIGMA:.4f}) on rd['actions']",
          flush=True)

# Suppress per-episode MP4 saving by default (the success rate doesn't need it, and the
# full sweep would write ~16k files). Set QUANT_SAVE_VIDEOS=1 to keep the official behavior.
if os.environ.get("QUANT_SAVE_VIDEOS", "0") != "1":
    R.save_rollout_video = lambda *a, **k: None
    R.save_rollout_video_with_future_image_predictions = lambda *a, **k: None

if __name__ == "__main__":
    print(f"[QUANT] launching official eval_libero with QUANT_WBITS={_QUANT_WBITS}", flush=True)
    R.eval_libero()  # draccus parses the official CLI flags from sys.argv
