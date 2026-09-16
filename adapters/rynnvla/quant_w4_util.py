"""HQQ W4/W3 g64 (axis=1) for RynnVLA-002.
W4 -> torch-native tinygemm (_weight_int4pack_mm); W3 (or any nbits!=4) -> pure HQQ PYTORCH
backend (tinygemm int4pack is 4-bit ONLY, so it is skipped for nbits!=4).
Quantizes the 224 backbone linears + lm_head; keeps action_head/embeddings bf16.
nbits is set with RYNN_NBITS by the evaluation and deviation scripts.
"""
import torch
import torch.nn as nn
from hqq.core.quantize import HQQLinear, BaseQuantizeConfig, HQQBackend
from hqq.backends.torchao import patch_hqq_to_aoint4


def quantize_model_w4(model, group_size=64, nbits=4, verbose=True):
    HQQLinear.set_backend(HQQBackend.PYTORCH)
    qcfg = BaseQuantizeConfig(nbits=nbits, group_size=group_size,
                              quant_zero=False, quant_scale=False, axis=1)
    targets = [n for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and (n.startswith("model.layers") or n == "lm_head")]
    assert len(targets) == 225, f"expected 225 target linears, got {len(targets)}"
    if verbose:
        _bk = "tinygemm-aoint4" if nbits == 4 else "hqq-pytorch"
        print(f">>> quantize_model_w4 nbits={nbits} backend={_bk} targets={len(targets)}", flush=True)
    for i, name in enumerate(targets):
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        attr = name.rsplit(".", 1)[-1]
        lin = getattr(parent, attr)
        hl = HQQLinear(lin, qcfg, compute_dtype=torch.bfloat16, device="cuda", del_orig=True)
        if not hasattr(hl, "device"):
            hl.device = torch.device("cuda:0")
        if nbits == 4:
            ao = patch_hqq_to_aoint4(hl, None)
            setattr(parent, attr, ao)
        else:
            setattr(parent, attr, hl)  # pure HQQ PYTORCH backend supports 3-bit
        if verbose and (i % 40 == 0 or i == len(targets) - 1):
            print(f"  quantized {i+1}/{len(targets)}: {name} "
                  f"(alloc {torch.cuda.memory_allocated()/2**30:.2f} GiB)", flush=True)
    torch.cuda.empty_cache()
    return model
