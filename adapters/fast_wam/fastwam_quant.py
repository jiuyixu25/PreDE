"""Quantization of the Fast-WAM DiT (model.mot) used by the deviation measurement.

Identical to the closed-loop hooks of patches/fastwam.diff: HQQ weight-only W4/W3/W2 with
group size 64 (PyTorch backend), or W4A4 SVDQuant layers from PREDE_QUANT_DIR; linears with
non-conforming shapes stay in bf16.
"""
import os
import sys

import torch
import torch.nn as nn

_QD = os.environ.get("PREDE_QUANT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cosmos_policy", "quant"))
if _QD not in sys.path:
    sys.path.insert(0, _QD)


def apply_quant(model, setting):
    """Quantize model.mot (the DiT). Returns (tag, n_quantized)."""
    targets = [(n, m) for n, m in model.mot.named_modules() if isinstance(m, nn.Linear)]
    if setting in ("W4-wt", "W3", "W2"):
        from hqq.core.quantize import HQQLinear, BaseQuantizeConfig, HQQBackend
        HQQLinear.set_backend(HQQBackend.PYTORCH)
        nbits = {"W4-wt": 4, "W3": 3, "W2": 2}[setting]
        qc = BaseQuantizeConfig(nbits=nbits, group_size=64, quant_zero=False, quant_scale=False, axis=1)
        n = 0
        for name, lin in targets:
            parent = model.mot.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model.mot
            setattr(parent, name.rsplit(".", 1)[-1],
                    HQQLinear(lin, qc, compute_dtype=lin.weight.dtype, device=str(model.device), del_orig=True))
            n += 1
        torch.cuda.empty_cache()
        return f"HQQ-W{nbits} g64 (weight-only)", n
    elif setting == "W4A4":
        from int4a4_svdq_linear import Int4A4SVDQLinear
        nq = nskip = 0
        for name, lin in targets:
            parent = model.mot.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model.mot
            try:
                setattr(parent, name.rsplit(".", 1)[-1], Int4A4SVDQLinear(lin).to(model.device))
                nq += 1
            except Exception:  # noqa: BLE001  (non-conforming shapes stay bf16, like the harness)
                nskip += 1
        torch.cuda.empty_cache()
        if nq == 0:
            raise RuntimeError("W4A4 quantized 0 of model.mot Linears")
        return f"W4A4-SVDQ ({nq} quantized, {nskip} kept bf16)", nq
    raise ValueError(setting)
