"""
Per-GROUP W4A8 Linear for the Cosmos DiT — QServe two-level quant (s1 per-channel fp16 + s2 per-group
G=128 integer) with the omniserve `qgemm_w4a8_per_group` kernel (built from omniserve for the target GPU).
Much finer weight quant than per-channel W4A8 -> should recover accuracy while keeping 4-bit weights.

Quant+packing verified correct (relerr 0.0002, cos 1.0000) in `quant/verify_w4a8_pg.py`.
Kernel args: gemm_forward_cuda(A_int8, qweight, s2_zeros, s2_scales, s1_scales, s_a, out).  (no a_ssum)
"""
from __future__ import annotations
import os
import sys
# Directory holding the compiled omniserve `qgemm_w4a8_per_group` extension (see adapters/README.md).
_PG_CANDIDATES = [
    os.environ.get("QSERVE_W4A8_PG_BUILD", ""),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor", "w4a8_pg_build"),
]
for _p in _PG_CANDIDATES:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
import torch
import torch.nn as nn
import qgemm_w4a8_per_group as _pg
import viditq_extension.fused as fused

G = 128
_QUANT_SUM = fused.quant_sum


def quant_w4_pergroup(W):
    OC, IC = W.shape
    Wf = W.detach().float()
    # magic-119: W->int8 in [-119,119] gives headroom so the scaled-zero (-s2_zero*s2 ~= gmin) stays in int8.
    s1 = (Wf.abs().amax(dim=1, keepdim=True) / 119.0).clamp_min(1e-8)
    W_int8 = torch.clamp(torch.round(Wf / s1), -119, 119)
    Wg = W_int8.reshape(OC, IC // G, G)
    gmin = Wg.amin(dim=-1, keepdim=True); gmax = Wg.amax(dim=-1, keepdim=True)
    s2 = torch.clamp(torch.round((gmax - gmin) / 15.0), min=1)            # per-group int scale, NO cap
    s2_zero = torch.round(-gmin / s2)                                    # NO clamp (may be <0 for all-+ groups)
    W_uint4 = torch.clamp(torch.round(Wg / s2) + s2_zero, 0, 15).to(torch.int8).reshape(OC, IC)
    return W_uint4, s1.squeeze(1).half(), s2.squeeze(-1), s2_zero.squeeze(-1)


def pack_qweight(W_uint4):
    OC, IC = W_uint4.shape
    r = (W_uint4.reshape(OC // 32, 2, 2, 8, IC // 32, 2, 4, 4).permute(0, 4, 3, 6, 1, 5, 2, 7).contiguous())
    r = r.permute(0, 1, 2, 3, 5, 6, 7, 4).contiguous().to(torch.int8)
    packed = (r[..., 1] << 4) + r[..., 0]
    return packed.reshape(OC // 32, IC // 32, 32, 16).reshape(OC, IC // 2).contiguous()


def _reorder_oc(t, OC, nkg):
    t = t.reshape(OC, nkg).transpose(0, 1).contiguous()
    t = t.reshape(nkg, OC // 32, 32).reshape(nkg, OC // 32, 4, 8).transpose(-2, -1).contiguous()
    return t.reshape(nkg, OC).contiguous()


def pack_s2(s2_scale, s2_zero, OC, IC):
    nkg = IC // G
    s2s = _reorder_oc(s2_scale.to(torch.int8), OC, nkg)
    s2z = _reorder_oc((-s2_zero).to(torch.int32), OC, nkg).to(torch.int8)
    s2z = (s2z.to(torch.int32) * s2s.to(torch.int32)).to(torch.int8)
    return s2s.contiguous(), s2z.contiguous()


class Int4A8PerGroupViditqLinear(nn.Module):
    """Drop-in nn.Linear using QServe per-group W4A8. Requires N%32==0, K%32==0, K%128==0."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        N, K = lin.weight.shape
        assert N % 32 == 0 and K % 32 == 0 and K % G == 0, f"per-group W4A8 needs N%32,K%32,K%128; got [{N},{K}]"
        W_uint4, s1, s2, s2z = quant_w4_pergroup(lin.weight.data)
        s2s, s2zeros = pack_s2(s2, s2z, N, K)
        self.register_buffer("qweight", pack_qweight(W_uint4))       # [N, K//2] int8
        self.register_buffer("s2_scales", s2s)                       # [K//G, N] int8
        self.register_buffer("s2_zeros", s2zeros)                    # [K//G, N] int8
        self.register_buffer("s1_scales", s1.contiguous())          # [N] fp16
        bias = lin.bias.data.to(torch.float16) if lin.bias is not None else \
            torch.zeros(N, dtype=torch.float16, device=lin.weight.device)
        self.register_buffer("bias", bias)
        self.N, self.K = N, K

    @torch.no_grad()
    def forward(self, x):
        orig = x.shape
        xf = x.reshape(-1, self.K).half().contiguous()
        M = xf.shape[0]
        s_a = torch.empty(M, dtype=torch.float16, device=xf.device)
        _dummy = torch.empty(M, dtype=torch.float16, device=xf.device)
        A_int8 = _QUANT_SUM(xf, _dummy, s_a)                         # int8 + per-token scale (sum unused)
        out = torch.zeros(M, self.N, dtype=torch.float16, device=xf.device)
        _pg.gemm_forward_cuda(A_int8, self.qweight, self.s2_zeros, self.s2_scales, self.s1_scales, s_a, out)
        out = out + self.bias
        return out.to(x.dtype).reshape(*orig[:-1], self.N)
