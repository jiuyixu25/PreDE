"""
W8A8 Linear for the Cosmos DiT using ViDiT-Q's FUSED int8 kernel.

The naive torch._int_mm path is SLOWER than bf16 on sm_120 (unfused quant/dequant +
Blackwell's fast bf16). ViDiT-Q's `w8a8_of16_bias_weight_sym` fuses GEMM+dequant+bias
into one kernel (~4x over bf16 at the GEMM level). Here we wrap it as a drop-in Linear:
  - weight: pre-quantized INT8, per-output-channel symmetric scale.
  - activation: per-token (per-row) dynamic INT8 quant each forward (still unfused —
    that overhead is what this benchmark measures; if it dominates we move the act-quant
    into a fused layernorm-quant kernel).

Run `python quant/int8_viditq_linear.py` for the per-layer bf16-vs-W8A8 benchmark.
"""
from __future__ import annotations
import torch
import torch.nn as nn

import viditq_extension.qgemm as qgemm
import viditq_extension.fused as fused

# The fast fused kernel on sm_120 is the symmetric-weight + bias variant (137 TFLOPS vs
# bf16 34 TFLOPS at 8192x4096x4096; the *_qserve variant is slow on Blackwell).
_W8A8 = qgemm.w8a8_of16_bias_weight_sym
# ViDiT-Q's fused per-token quant (amax+round+cast+sum in one kernel) — replaces the
# unfused PyTorch act-quant that measurably eats the GEMM saving at M~1764.
_QUANT_SUM = fused.quant_sum


def quantize_weight_int8_per_channel(w: torch.Tensor):
    """w [N,K] -> (int8 [N,K], scale_weight [N] fp16), symmetric per-output-channel."""
    wf = w.detach().float()
    sw = (wf.abs().amax(dim=1) / 127.0).clamp_min(1e-8)           # [N]
    wq = torch.clamp(torch.round(wf / sw[:, None]), -127, 127).to(torch.int8)
    return wq.contiguous(), sw.to(torch.float16)


class Int8ViditqLinear(nn.Module):
    """Drop-in replacement for nn.Linear using ViDiT-Q's fused w8a8 kernel."""

    def __init__(self, lin: nn.Linear, pad_to: int = 256, fused_quant: bool = True):
        super().__init__()
        N, K = lin.weight.shape
        wq, sw = quantize_weight_int8_per_channel(lin.weight.data)
        self.register_buffer("weight_int8", wq)                   # [N,K] int8
        self.register_buffer("scale_weight", sw)                  # [N] fp16
        bias = lin.bias.data.to(torch.float16) if lin.bias is not None else \
            torch.zeros(N, dtype=torch.float16, device=lin.weight.device)
        self.register_buffer("bias", bias)                        # [N] fp16
        self.N, self.K, self.pad_to, self.fused_quant = N, K, pad_to, fused_quant

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        xf = x.reshape(-1, self.K)
        M = xf.shape[0]
        # kernel wants M a multiple of the CTA tile; pad rows with zeros if needed
        pad = (-M) % self.pad_to
        if pad:
            xf = torch.cat([xf, xf.new_zeros(pad, self.K)], dim=0)
        if self.fused_quant:
            # one fused kernel: per-token amax -> scale -> round -> int8 (+ row-sum we ignore)
            xh = xf.half().contiguous()
            sx = torch.empty(xh.shape[0], dtype=torch.float16, device=xh.device)
            osum = torch.empty(xh.shape[0], dtype=torch.float16, device=xh.device)
            xq = _QUANT_SUM(xh, osum, sx)
        else:
            sx = (xf.abs().amax(dim=1) / 127.0).clamp_min(1e-8)       # [M(+pad)]
            xq = torch.clamp(torch.round(xf / sx[:, None]), -127, 127).to(torch.int8)
            sx = sx.to(torch.float16)
        out = _W8A8(xq, self.weight_int8, self.bias, sx, self.scale_weight)
        if pad:
            out = out[:M]
        return out.to(x.dtype).reshape(*orig[:-1], self.N)


def _bench():
    import time
    torch.manual_seed(0)
    dev = "cuda"

    def bench(fn, *a, it=100, wu=20):
        for _ in range(wu): fn(*a)
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(it): fn(*a)
        torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1000

    print("Cosmos DiT shapes — bf16 nn.Linear vs Int8ViditqLinear (INCLUDING act-quant), RTX 5080")
    print(f"{'name (M:K->N)':<24}{'bf16 ms':>10}{'W8A8 ms':>10}{'speedup':>9}{'relerr':>9}")
    shapes = [("attn 4096:2048->2048", 4096, 2048, 2048),
              ("mlp1 4096:2048->8192", 4096, 2048, 8192),
              ("mlp2 4096:8192->2048", 4096, 8192, 2048),
              ("attn 8192:2048->2048", 8192, 2048, 2048)]
    for name, M, K, N in shapes:
        lin = nn.Linear(K, N, bias=True).cuda().to(torch.bfloat16)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        q = Int8ViditqLinear(lin)
        yref = lin(x).float(); yq = q(x).float()
        relerr = ((yref - yq).abs().mean() / yref.abs().mean()).item()
        tb = bench(lambda: lin(x)); tq = bench(lambda: q(x))
        print(f"{name:<24}{tb:>10.3f}{tq:>10.3f}{tb/tq:>8.2f}x{relerr:>9.4f}")
    print("INT8_LINEAR_BENCH_DONE")


if __name__ == "__main__":
    _bench()
