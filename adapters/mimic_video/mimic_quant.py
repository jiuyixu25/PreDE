"""
Quantization injection for mimic-video (frozen Cosmos-Predict2-2B MiniTrainDIT backbone
+ World2Action DiT decoder) — reuses the cosmos-policy kernel wrappers.

Env: QUANT_MODE = bf16 (no-op) | w4a4_svdq        (QUANT_W4A4_PRECISION auto: int4 on sm<10)
                | hqq_real  (real packed HQQLinear weight-only; MIMIC_NBITS=3 -> W3, group_size=64,
                             HQQBackend.PYTORCH, compute_dtype = each linear's own weight dtype;
                             deeper VRAM than W4A4, NO low-bit GEMM kernel -> memory-only, no speedup)
     QUANT_SCOPE = backbone (default) | both      (also quantize the action-decoder DiT)
     QUANT_GROUP = 64 (default, hqq group size)   MIMIC_NBITS = 3 (default for hqq_real)

Selector: MiniTrainDIT blocks' 2D linears (self_attn q/k/v/output_proj, cross_attn, mlp fc
layers), excluding adaLN/embedders/final — same policy as cosmos-policy's 280-linear gate.
"""
import os
import sys

sys.path.insert(0, os.environ.get("PREDE_QUANT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cosmos_policy", "quant")))

import torch
import torch.nn as nn

_INCLUDE = ("self_attn.", "cross_attn.", "mlp.")
_EXCLUDE = ("adaln", "ada_ln", "embedder", "final", "t_embed", "norm")


def select_dit_linears(dit: nn.Module, prefix: str) -> list:
    names = []
    for n, m in dit.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        ln = n.lower()
        if not n.startswith("blocks."):
            continue
        if any(s in ln for s in _EXCLUDE):
            continue
        if any(s in n for s in _INCLUDE):
            names.append(n)
    print(f"[MIMIC-QUANT] {prefix}: selected {len(names)} linears "
          f"(shapes {sorted({(dit.get_submodule(x).in_features, dit.get_submodule(x).out_features) for x in names})})")
    return names


def _swap(dit: nn.Module, names: list, mk):
    for name in names:
        parent = dit.get_submodule(name.rsplit(".", 1)[0])
        child = name.rsplit(".", 1)[1]
        setattr(parent, child, mk(getattr(parent, child)))
    torch.cuda.empty_cache()


def _dit_targets(pipeline):
    """(tag, dit) list honoring QUANT_SCOPE."""
    scope = os.environ.get("QUANT_SCOPE", "backbone")
    targets = [("video_backbone", pipeline.video2world_pipeline.dit)]
    if scope == "both":
        targets.append(("action_decoder", pipeline.world2action_pipeline.dit))
    return scope, targets


def _apply_hqq(pipeline) -> str:
    """Real packed HQQLinear weight-only (W3 by default) on the video_backbone DiT linears.
    PyTorch backend: dequant-in-torch (portable, no custom kernel) -> reduces VRAM (del_orig frees
    the bf16 weight) but does NOT accelerate. compute_dtype = each linear's own weight dtype (the
    same self-adapting fix used for UVA). Prints '... W<nbits>' so the weekend harness can self-verify."""
    from hqq.core.quantize import HQQLinear, BaseQuantizeConfig, HQQBackend
    HQQLinear.set_backend(HQQBackend.PYTORCH)
    nbits = int(os.environ.get("MIMIC_NBITS", "3"))
    gs = int(os.environ.get("QUANT_GROUP", "64"))
    scope, targets = _dit_targets(pipeline)
    total = 0
    for tag, dit in targets:
        names = select_dit_linears(dit, tag)
        assert (len(names) >= 200 if tag == "video_backbone" else len(names) > 0), \
            f"[MIMIC-QUANT] GATE: suspicious selector count for {tag}: {len(names)}"
        qc = BaseQuantizeConfig(nbits=nbits, group_size=gs, quant_zero=False, quant_scale=False, axis=1)

        def _mk(lin, _qc=qc):
            return HQQLinear(lin, _qc, compute_dtype=lin.weight.dtype, device="cuda", del_orig=True)

        _swap(dit, names, _mk)
        total += len(names)
    print(f"[MIMIC-QUANT] REAL HQQLinear W{nbits} g{gs} (packed storage, real VRAM saving; PyTorch "
          f"backend = memory-only, no GEMM speedup) applied to {total} DiT linears (scope={scope}); "
          f"adaLN/embed/final kept bf16.", flush=True)
    return f"hqq_real_W{nbits}[{scope}]"


def _apply_fused_act(pipeline, mode: str) -> str:
    """Weight+activation quant on the backbone (or both) DiT linears, sharing the SAME 280-linear
    selector as the other modes. Only the drop-in Linear class differs:
      w4a4_svdq -> Int4A4SVDQLinear (Nunchaku W4A4, real fused kernel; NVFP4 sm120 / int4 sm<10)
      w8a8      -> Int8SimLinear    (ViDiT-Q W8A8 numerics via a portable dequantized matmul; the
                   fused viditq_extension kernel is absent in mimic's venv and unbuilt for sm89, and
                   it changes only latency, not SR -> this is a faithful *accuracy* measurement)."""
    if mode == "w8a8":
        from int8_sim_linear import Int8SimLinear
        mk, label = (lambda lin: Int8SimLinear(lin)), "W8A8 (ViDiT-Q INT8 numerics, portable GEMM)"
    else:
        from int4a4_svdq_linear import Int4A4SVDQLinear
        mk, label = (lambda lin: Int4A4SVDQLinear(lin)), "W4A4 SVDQuant"
    scope = os.environ.get("QUANT_SCOPE", "backbone")
    targets = [("video_backbone", pipeline.video2world_pipeline.dit)]
    if scope == "both":
        targets.append(("action_decoder", pipeline.world2action_pipeline.dit))
    total = 0
    for tag, dit in targets:
        names = select_dit_linears(dit, tag)
        assert len(names) >= 200 if tag == "video_backbone" else len(names) > 0, \
            f"[MIMIC-QUANT] GATE: suspicious selector count for {tag}: {len(names)}"
        _swap(dit, names, mk)
        total += len(names)
    print(f"[MIMIC-QUANT] {label} applied to {total} linears (scope={scope}).", flush=True)
    return f"{mode}[{scope}]"


def apply_quant_from_env(pipeline) -> str:
    """pipeline = Video2World2ActionPipeline(video2world_pipe, world2action_pipe)."""
    mode = os.environ.get("QUANT_MODE", "bf16").lower()
    if mode in ("", "bf16", "weightonly"):
        print("[MIMIC-QUANT] bf16 reference (no quantization).", flush=True)
        return "bf16"
    if mode == "hqq_real":
        return _apply_hqq(pipeline)
    if mode in ("w4a4_svdq", "w8a8"):
        return _apply_fused_act(pipeline, mode)
    raise ValueError(f"unsupported QUANT_MODE for mimic: {mode!r} "
                     f"(supported: bf16 | w4a4_svdq | w8a8 | hqq_real)")
