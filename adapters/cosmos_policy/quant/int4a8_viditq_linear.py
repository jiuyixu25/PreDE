"""
W4A8 Linear for the Cosmos DiT using ViDiT-Q's (verbatim QServe) fused kernel
`qgemm.w4a8_of16_nobias_weight_asym_qserve` — 4-bit per-channel asymmetric weight + INT8 per-token
activation, INT8 tensor-core compute. nvcc-AOT-compiled for sm_120 (runs on Blackwell, unlike gemlite).

Packing ported EXACTLY from omniserve `w4a8_linear.py` (per-channel path) and verified correct
(relerr ~0.001, cos 1.0000) in `quant/verify_w4a8.py`. Activation quant uses the fused `quant_sum`
kernel, which returns int8 + per-token scale + row-sum (a_ssum) in one pass — exactly the kernel's args.

Weight storage: 4-bit (qweight [N, K//2] int8) -> 4x smaller than bf16, 2x smaller than W8A8.
"""
from __future__ import annotations
import torch
import torch.nn as nn

import viditq_extension.qgemm as qgemm
import viditq_extension.fused as fused

_W4A8 = qgemm.w4a8_of16_nobias_weight_asym_qserve
_QUANT_SUM = fused.quant_sum


def quant_w4_perchn(W: torch.Tensor):
    """Per-output-channel asymmetric UINT4. -> (W_uint4 int8 [N,K], s1 [N] fp16, zero [N] fp16)."""
    Wf = W.detach().float()
    wmin = Wf.amin(dim=1, keepdim=True)
    wmax = Wf.amax(dim=1, keepdim=True)
    s1 = ((wmax - wmin) / 15.0).clamp_min(1e-8)
    zero = torch.round(-wmin / s1)
    W_uint4 = torch.clamp(torch.round(Wf / s1) + zero, 0, 15).to(torch.int8)
    return W_uint4, s1.squeeze(1).half(), zero.squeeze(1)


def pack_w4a8_perchn(W_uint4: torch.Tensor) -> torch.Tensor:
    """EXACT omniserve per-channel 4-bit tensor-core packing. W_uint4 int8 [OC,IC] in 0..15 -> [OC, IC//2] int8."""
    OC, IC = W_uint4.shape
    r = (W_uint4.reshape(OC // 32, 2, 2, 8, IC // 32, 2, 4, 4)
         .permute(0, 4, 3, 6, 1, 5, 2, 7).contiguous())
    r = r.permute(0, 1, 2, 3, 5, 6, 7, 4).contiguous().to(torch.int8)
    packed = (r[..., 1] << 4) + r[..., 0]
    packed = packed.reshape(OC // 32, IC // 32, 32, 16).reshape(OC, IC // 2)
    return packed.contiguous()


class Int4A8ViditqLinear(nn.Module):
    """Drop-in nn.Linear replacement using the QServe W4A8 kernel. Requires out%32==0, in%32==0."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        N, K = lin.weight.shape
        assert N % 32 == 0 and K % 32 == 0, f"W4A8 needs N,K %32==0, got [{N},{K}]"
        W_uint4, s1, zero = quant_w4_perchn(lin.weight.data)
        self.register_buffer("qweight", pack_w4a8_perchn(W_uint4))          # [N, K//2] int8
        self.register_buffer("s1_scales", s1.contiguous())                  # [N] fp16
        self.register_buffer("s1_szeros", (zero.float() * s1.float()).half().contiguous())  # [N] fp16
        bias = lin.bias.data.to(torch.float16) if lin.bias is not None else \
            torch.zeros(N, dtype=torch.float16, device=lin.weight.device)
        self.register_buffer("bias", bias)                                  # [N] fp16
        self.N, self.K = N, K

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        xf = x.reshape(-1, self.K).half().contiguous()
        M = xf.shape[0]
        s_a = torch.empty(M, dtype=torch.float16, device=xf.device)
        a_ssum = torch.empty(M, dtype=torch.float16, device=xf.device)
        A_int8 = _QUANT_SUM(xf, a_ssum, s_a)                                # fused int8 + scale + row-sum
        out = torch.zeros(M, self.N, dtype=torch.float16, device=xf.device)
        _W4A8(A_int8, self.qweight, self.s1_scales, s_a, self.s1_szeros, a_ssum, out)
        out = out + self.bias
        return out.to(x.dtype).reshape(*orig[:-1], self.N)

    def weight_bytes(self) -> int:
        return (self.qweight.numel() + 2 * self.s1_scales.numel() * 2)      # qweight int8 + fp16 scales/zeros


def _bench():
    import time
    from int8_viditq_linear import Int8ViditqLinear

    def bench(fn, it=100, wu=25):
        for _ in range(wu): fn()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(it): fn()
        torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1000

    print("Cosmos DiT shapes (M=1764) — bf16 vs W8A8 vs W4A8 (RTX 5080): speed + weight memory")
    print(f"{'shape (M:K->N)':<22}{'bf16':>7}{'W8A8':>7}{'W4A8':>7}{'W8sp':>7}{'W4sp':>7}"
          f"{'W4relerr':>9}{'wt bf16':>9}{'wt W4':>8}{'mem↓':>7}")
    for name, M, K, N in [("attn 1764:2048->2048", 1764, 2048, 2048),
                          ("mlp1 1764:2048->8192", 1764, 2048, 8192),
                          ("mlp2 1764:8192->2048", 1764, 8192, 2048)]:
        lin = nn.Linear(K, N, bias=True).cuda().to(torch.bfloat16)
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        yref = lin(x).float()
        q8 = Int8ViditqLinear(lin)
        q4 = Int4A8ViditqLinear(lin)
        rel4 = ((yref - q4(x).float()).abs().mean() / yref.abs().mean()).item()
        tb = bench(lambda: lin(x)); t8 = bench(lambda: q8(x)); t4 = bench(lambda: q4(x))
        wt_bf16 = N * K * 2 / 1e6                                            # MB
        wt_w4 = q4.weight_bytes() / 1e6
        print(f"{name:<22}{tb:>7.3f}{t8:>7.3f}{t4:>7.3f}{tb/t8:>6.2f}x{tb/t4:>6.2f}x"
              f"{rel4:>9.4f}{wt_bf16:>8.1f}M{wt_w4:>7.1f}M{wt_bf16/wt_w4:>6.1f}x")
    print("INT4A8_BENCH_DONE")


if __name__ == "__main__":
    _bench()
