"""
Shared quantization-injection helpers (benchmark-agnostic).

Reads env:
  QUANT_MODE   : weightonly | w8a8 | w4a8 | w4a8_pg | w4a4_svdq | hqq_real  (default weightonly)
  QUANT_WBITS  : bits for weightonly/hqq_real (16 = bf16 reference)
  QUANT_METHOD : rtn_perchannel | rtn_group | hqq   (weightonly only)
  QUANT_GROUP  : group size (default 128; the HQQ configurations in the paper set 64)

Used by quant/run_eval_quant.py (LIBERO) and quant/run_robocasa_eval_quant.py (RoboCasa).
The DiT selector is identical across benchmarks (same minimal_v4_dit backbone, 280 linears).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fakequant import WeightOnlyFakeQuantizer, select_dit_linear_weights  # noqa: E402

QUANT_MODE = os.environ.get("QUANT_MODE", "weightonly").lower()
QUANT_WBITS = int(os.environ.get("QUANT_WBITS", "16"))
QUANT_METHOD = os.environ.get("QUANT_METHOD", "rtn_perchannel")
QUANT_GROUP = int(os.environ.get("QUANT_GROUP", "128"))


def _mods(model):
    selected, _ = select_dit_linear_weights(model)
    mods = sorted({n[: -len(".weight")] for n in selected})
    assert len(mods) == 280, f"[QUANT] GATE FAILED: expected 280 DiT linears, got {len(mods)}"
    return mods


def _swap(model, mk):
    for mn in _mods(model):
        parent = model.get_submodule(mn.rsplit(".", 1)[0])
        child = mn.rsplit(".", 1)[1]
        setattr(parent, child, mk(getattr(parent, child)))
    import torch
    torch.cuda.empty_cache()


def apply_quant_from_env(model) -> str:
    """Apply the env-selected quantization to the model's DiT. Returns a human tag."""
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
    if QUANT_MODE == "w8a8":
        from int8_viditq_linear import Int8ViditqLinear
        _swap(model, lambda lin: Int8ViditqLinear(lin))
        tag = "REAL fused W8A8 (ViDiT-Q INT8)"
    elif QUANT_MODE == "w4a8":
        from int4a8_viditq_linear import Int4A8ViditqLinear
        from int8_viditq_linear import Int8ViditqLinear
        _swap(model, lambda lin: Int4A8ViditqLinear(lin)
              if (lin.weight.shape[0] % 32 == 0 and lin.weight.shape[1] % 32 == 0)
              else Int8ViditqLinear(lin))
        tag = "W4A8 per-channel (QServe)"
    elif QUANT_MODE == "w4a8_pg":
        from int4a8_pergroup_viditq_linear import Int4A8PerGroupViditqLinear
        from int8_viditq_linear import Int8ViditqLinear
        _swap(model, lambda lin: Int4A8PerGroupViditqLinear(lin)
              if (lin.weight.shape[0] % 32 == 0 and lin.weight.shape[1] % 128 == 0)
              else Int8ViditqLinear(lin))
        tag = "W4A8 per-group (QServe two-level)"
    elif QUANT_MODE == "w4a4_svdq":
        from int4a4_svdq_linear import Int4A4SVDQLinear
        _swap(model, lambda lin: Int4A4SVDQLinear(lin))
        tag = "W4A4 SVDQuant (NVFP4 + svd32, Nunchaku)"
    elif QUANT_MODE == "hqq_real":
        import torch
        from hqq.core.quantize import BaseQuantizeConfig, HQQBackend, HQQLinear
        HQQLinear.set_backend(HQQBackend.PYTORCH)
        nbits = QUANT_WBITS if 2 <= QUANT_WBITS < 16 else 3
        gs = QUANT_GROUP if QUANT_GROUP else 64
        qc = BaseQuantizeConfig(nbits=nbits, group_size=gs, quant_zero=False, quant_scale=False, axis=1)
        _swap(model, lambda lin: HQQLinear(lin, qc, compute_dtype=torch.bfloat16, device="cuda", del_orig=True))
        tag = f"REAL HQQLinear W{nbits} g{gs} (packed)"
    elif QUANT_MODE == "weightonly":
        if QUANT_WBITS == 16:
            tag = "W16 = bf16 reference (no quantization)"
        elif 2 <= QUANT_WBITS < 16:
            selected, _ = select_dit_linear_weights(model)
            assert len(selected) == 280
            WeightOnlyFakeQuantizer(model, selected, method=QUANT_METHOD,
                                    group_size=QUANT_GROUP).set_bits(QUANT_WBITS)
            tag = f"weight-only W{QUANT_WBITS} method={QUANT_METHOD} g{QUANT_GROUP} (fake-quant)"
        else:
            raise ValueError(f"QUANT_WBITS must be in [2,16], got {QUANT_WBITS}")
    else:
        raise ValueError(f"unknown QUANT_MODE: {QUANT_MODE!r}")
    print(f"[QUANT] {tag} applied to the 280 DiT linears; adaLN/embed/final bf16.", flush=True)
    return tag
