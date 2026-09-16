"""
Quantization injection for UVA (MAR backbone) — reuses the Cosmos quant kernel wrappers.

Selector: the 96 bulk transformer linears = {encoder,decoder}_blocks x {attn.qkv, attn.proj,
mlp.fc1, mlp.fc2} (24 blocks x 4, ~170M params; shapes 768/2304/3072 — all %128).
Kept in fp32: embedders (z_proj*, decoder_embed, *_proj_cond), diffusion heads
(diffloss/diffactloss — small and action-critical), CLIP text_model, norms.

Env: QUANT_MODE = bf16 (no-op) | w8a8 | w4a4_svdq | hqq_real (+QUANT_WBITS/QUANT_GROUP)
The fused kernels need the torch and NVIDIA libraries of the environment on LD_LIBRARY_PATH.
"""
import os
import re
import sys

# The quantized linear layers live in adapters/cosmos_policy/quant (set PREDE_QUANT_DIR if copied elsewhere).
sys.path.insert(0, os.environ.get("PREDE_QUANT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cosmos_policy", "quant")))

import torch
import torch.nn as nn

_PATTERN = re.compile(
    r"^model\.(encoder|decoder)_blocks\.\d+\.(attn\.(qkv|proj)|mlp\.fc[12])$"
)


def select_uva_linears(policy) -> list:
    names = [n for n, m in policy.named_modules()
             if isinstance(m, nn.Linear) and _PATTERN.match(n)]
    assert len(names) == 96, f"[UVA-QUANT] GATE FAILED: expected 96 MAR linears, got {len(names)}"
    return sorted(names)


def _swap(policy, mk):
    for name in select_uva_linears(policy):
        parent = policy.get_submodule(name.rsplit(".", 1)[0])
        child = name.rsplit(".", 1)[1]
        setattr(parent, child, mk(getattr(parent, child)))
    torch.cuda.empty_cache()


def _apply_head_fewstep(policy):
    """UVA_HEAD_STEPS=<n>: rebuild the action head's gen_diffusion with n-step respacing
    (official act_diff_testing_steps=100). Independent lever, composes with any QUANT_MODE."""
    steps = os.environ.get("UVA_HEAD_STEPS", "")
    if not steps:
        return
    from unified_video_action.model.autoregressive.diffusion import create_diffusion
    heads = [m for _, m in policy.named_modules()
             if hasattr(m, "gen_diffusion") and hasattr(m, "net")]
    assert heads, "[UVA-QUANT] UVA_HEAD_STEPS set but no diffusion head found"
    for h in heads:
        h.gen_diffusion = create_diffusion(timestep_respacing=steps, noise_schedule="cosine")
    print(f"[UVA-QUANT] action-head few-step: gen_diffusion respaced to {steps} steps "
          f"({len(heads)} head(s)).", flush=True)


def _apply_noise_delta(policy):
    """UVA_NOISE_DELTA=<x>: iid Gaussian noise on predict_action()['action'], calibrated so
    E|noise| per element = x — the SAME unnormalized executed-action space as
    proxy_uva_cliff.py's offline L1 metric. Delta-sweep lever; composes with any QUANT_MODE."""
    nd = float(os.environ.get("UVA_NOISE_DELTA", "0"))
    if nd <= 0:
        return
    import math
    sigma = nd * math.sqrt(math.pi / 2.0)
    orig_pa = policy.predict_action

    def _pa_noise(*a, **k):
        out = orig_pa(*a, **k)
        act = out["action"]
        out["action"] = act + (sigma * torch.randn_like(act.float())).to(act.dtype)
        return out

    policy.predict_action = _pa_noise
    print(f"[UVA-QUANT] delta-sweep noise: E|noise|={nd} (sigma={sigma:.4f}) "
          f"on predict_action()['action']", flush=True)


def apply_quant_from_env(policy) -> str:
    _apply_head_fewstep(policy)
    _apply_noise_delta(policy)
    mode = os.environ.get("QUANT_MODE", "bf16").lower()
    # T0.8: reproducible quantizer draws + draw fingerprint.
    # QUANT_DRAW_SEED pins the RNG so a delta-bar run and an SR run can share ONE draw;
    # the rng-state hash identifies the draw either way (construction is a deterministic
    # function of the RNG state for svd_lowrank-based quantizers).
    import hashlib as _hl
    import torch as _torch
    if "QUANT_DRAW_SEED" in os.environ:
        _ds = int(os.environ["QUANT_DRAW_SEED"])
        _torch.manual_seed(_ds)
        _torch.cuda.manual_seed_all(_ds)
    _fp = _hl.sha256(_torch.get_rng_state().numpy().tobytes()).hexdigest()[:12]
    print(f"[QUANT-DRAW] seed={os.environ.get('QUANT_DRAW_SEED', 'unset')} rng_fp={_fp}", flush=True)
    if mode in ("bf16", "weightonly", ""):
        print("[UVA-QUANT] bf16/fp32 reference (no quantization).", flush=True)
        return "bf16"
    if mode == "w8a8":
        from int8_viditq_linear import Int8ViditqLinear
        _swap(policy, lambda lin: Int8ViditqLinear(lin))
        tag = "REAL fused W8A8 (ViDiT-Q INT8)"
    elif mode == "w4a4_svdq":
        from int4a4_svdq_linear import Int4A4SVDQLinear
        _swap(policy, lambda lin: Int4A4SVDQLinear(lin))
        tag = "W4A4 SVDQuant (NVFP4 + svd32, Nunchaku)"
    elif mode == "hqq_real":
        from hqq.core.quantize import BaseQuantizeConfig, HQQBackend, HQQLinear
        HQQLinear.set_backend(HQQBackend.PYTORCH)
        nbits = int(os.environ.get("QUANT_WBITS", "3"))
        gs = int(os.environ.get("QUANT_GROUP", "64"))
        qc = BaseQuantizeConfig(nbits=nbits, group_size=gs, quant_zero=False, quant_scale=False, axis=1)
        _swap(policy, lambda lin: HQQLinear(lin, qc, compute_dtype=lin.weight.dtype, device="cuda", del_orig=True))
        tag = f"REAL HQQLinear W{nbits} g{gs}"
    else:
        raise ValueError(f"unknown QUANT_MODE: {mode!r}")
    print(f"[UVA-QUANT] {tag} applied to 96 MAR linears (enc+dec blocks); "
          f"heads/embedders/CLIP kept fp32.", flush=True)
    return tag
