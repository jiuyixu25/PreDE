"""
W4A4 SVDQuant (NVFP4 + rank-32 low-rank) drop-in Linear for the Cosmos DiT.

Kernel: Nunchaku `SVDQW4A4Linear` (precision='nvfp4') — official 1.2.0+torch2.7-cp310 wheel in the
cosmos venv; imported via stub (nunchaku's package __init__ clashes with cosmos' diffusers).
Quant+packing: DeepCompressor's reference converter (verified: one-hot weight path EXACT,
gaussian relerr ~9.5% = fp4 act-quant noise; see quant/verify_w4a4_svdq.py).

Scheme per layer: W ≈ up@down (SVD rank-32, svd_lowrank) + E2M1(codes)·wtscale·wscales_e4m3[block16].
v1: smooth=1 (no activation smoothing / calibration yet — SVDQuant's accuracy lever, add if needed).
"""
from __future__ import annotations

import importlib
import os
import sys
import types

import torch
import torch.nn as nn

_DC_CANDIDATES = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "deepcompressor_repo"),
    os.environ.get("DEEPCOMPRESSOR_DIR", ""),
]
for _p in _DC_CANDIDATES:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
from deepcompressor.backend.nunchaku.utils import convert_to_nunchaku_w4x4y16_linear_weight

try:
    from nunchaku.models.linear import SVDQW4A4Linear
except Exception:
    _site = os.path.dirname(os.path.dirname(torch.__file__))
    for _n, _s in [("nunchaku", "nunchaku"), ("nunchaku.models", "nunchaku/models"),
                   ("nunchaku.ops", "nunchaku/ops")]:
        if _n not in sys.modules or not hasattr(sys.modules[_n], "__path__"):
            _m = types.ModuleType(_n)
            _m.__path__ = [os.path.join(_site, _s)]
            sys.modules[_n] = _m
    SVDQW4A4Linear = importlib.import_module("nunchaku.models.linear").SVDQW4A4Linear

RANK = 32


def _nvfp4_calib(R32: torch.Tensor):
    N, K = R32.shape
    t = (R32.abs().max() / (6.0 * 448.0)).clamp_min(1e-12)
    t = float(t.to(torch.bfloat16).float())              # bf16-round (matches packed wtscale)
    s = (R32.reshape(N, K // 16, 16).abs().amax(-1) / (6.0 * t)).clamp_(min=2 ** -6, max=448.0)
    s = s.to(torch.float8_e4m3fn).float()                # e4m3-round (matches packed wscales)
    return t, s


class Int4A4SVDQLinear(nn.Module):
    """Drop-in nn.Linear replacement: NVFP4 W4A4 + rank-32 SVD low-rank branch (real kernel)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        N, K = lin.weight.shape
        assert K % 16 == 0 and N % 8 == 0, f"W4A4 needs K%16==0 (got [{N},{K}])"
        dev = lin.weight.device
        W32 = lin.weight.data.float()
        # SVD low-rank branch (randomized top-r: seconds even at 8192x2048, near-exact for r=32)
        U, S, V = torch.svd_lowrank(W32, q=RANK + 16, niter=4)
        down = V[:, :RANK].T.contiguous().to(torch.bfloat16)                   # (r, K)
        up = (U[:, :RANK] * S[:RANK].unsqueeze(0)).contiguous().to(torch.bfloat16)  # (N, r)
        L32 = up.float() @ down.float()
        R_bf16 = (W32 - L32).to(torch.bfloat16)
        t, s = _nvfp4_calib(R_bf16.float())
        bias = lin.bias.data.to(torch.bfloat16) if lin.bias is not None else None

        qw, scale, pbias, psmooth, plora, psub = convert_to_nunchaku_w4x4y16_linear_weight(
            R_bf16, scale=torch.tensor([t], dtype=torch.bfloat16, device=dev),
            bias=bias, smooth=None, lora=(down, up), float_point=True,
            subscale=s.to(torch.bfloat16).view(N, 1, K // 16, 1),
        )
        m = SVDQW4A4Linear(K, N, rank=RANK, bias=bias is not None, precision="nvfp4",
                           torch_dtype=torch.bfloat16, device=dev)
        m.qweight.data = qw
        m.wscales.data = psub.view(K // 16, N)
        m.wtscale = float(scale.float().item())
        m.smooth_factor.data = psmooth.view(-1)[:K]
        m.smooth_factor_orig.data = psmooth.view(-1)[:K]
        m.proj_down.data = plora[0]
        m.proj_up.data = plora[1]
        if bias is not None:
            m.bias.data = pbias.view(-1)[:N]
        self.inner = m
        self.N, self.K = N, K

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        out = self.inner(x.reshape(1, -1, self.K).to(torch.bfloat16))
        return out.to(x.dtype).reshape(*orig[:-1], self.N)
