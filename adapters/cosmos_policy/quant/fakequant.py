"""
Weight-only fake-quantization (PTQ baseline, Step 0) for the Cosmos Policy DiT.

Design choices (all deliberate for correctness):
  * We quantize the WEIGHT TENSORS in place (back up -> overwrite .data -> restore),
    NOT by swapping modules. This is class-agnostic (works for nn.Linear, te.Linear,
    fused modules) and has a tiny bug surface: the module's own forward keeps using
    `module.weight`, so behavior is identical to the real weight-only-quantized model.
  * "fake" quant = quantize then immediately dequantize back to the original dtype
    (bf16 here). This measures the ACCURACY of weight-only PTQ; it does NOT speed
    anything up (no low-bit kernels). That is the correct tool for an accuracy baseline.
  * Per-OUTPUT-channel symmetric quant (RTN, round-to-nearest). For an nn.Linear weight
    of shape [out, in], y = x @ W^T, so output channel o uses row W[o, :]; hence one
    scale per row -> reduce over dim 1. Symmetric restricted range [-qmax, qmax] with
    qmax = 2^(b-1) - 1 (e.g. 127 / 7 / 3 for 8 / 4 / 3 bit) keeps 0 exact and the range
    symmetric (the standard "symmetric INT" convention, e.g. TensorRT).

Run `python quant/fakequant.py` to execute the self-test (no model needed).
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def fake_quant_weight_per_channel(w: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Per-output-channel (dim 0) symmetric RTN fake-quant of a 2D weight matrix.

    Returns a tensor of the SAME shape and dtype as `w`, holding the dequantized
    (quantize->dequantize) weights. Math is done in fp32 for stability.
    """
    assert w.dim() == 2, f"expected 2D weight [out, in], got shape {tuple(w.shape)}"
    assert n_bits >= 2, f"n_bits must be >= 2, got {n_bits}"
    orig_dtype = w.dtype
    wf = w.detach().float()

    qmax = float(2 ** (n_bits - 1) - 1)              # symmetric restricted range
    amax = wf.abs().amax(dim=1, keepdim=True)         # [out, 1] per-output-channel
    # Guard all-zero rows: keep scale=1 so 0/1 -> round(0)=0 -> 0 (no NaN, exact zero).
    scale = torch.where(amax > 0, amax / qmax, torch.ones_like(amax))

    q = torch.clamp(torch.round(wf / scale), -qmax, qmax)
    w_dq = q * scale
    return w_dq.to(orig_dtype)


def _reshape_groups(wf: torch.Tensor, group_size: int) -> Tuple[torch.Tensor, int]:
    """Reshape [N, K] -> [N, G, gs] grouping along the INPUT dim. Falls back to per-channel
    (gs=K) if K is not divisible by group_size, so every DiT layer is handled safely."""
    N, K = wf.shape
    gs = group_size if (group_size and group_size > 0 and K % group_size == 0) else K
    return wf.reshape(N, K // gs, gs), gs


def fake_quant_weight_group_rtn(w: torch.Tensor, n_bits: int, group_size: int = 128) -> torch.Tensor:
    """Group-wise ASYMMETRIC RTN along the input dim (a per-group scale+zero-point).

    Finer granularity than per-channel + asymmetric range -> much better than per-channel
    symmetric RTN at low bits (this is the cheap first upgrade for sub-4-bit)."""
    assert w.dim() == 2 and n_bits >= 2
    wf = w.detach().float()
    N, K = wf.shape
    g, gs = _reshape_groups(wf, group_size)                  # [N, G, gs]
    qmax = float(2 ** n_bits - 1)                            # asymmetric full range [0, qmax]
    wmin = g.amin(dim=-1, keepdim=True)
    wmax = g.amax(dim=-1, keepdim=True)
    scale = ((wmax - wmin) / qmax).clamp_min(1e-8)
    zero = torch.round(-wmin / scale)                        # integer zero-point
    q = torch.clamp(torch.round(g / scale) + zero, 0.0, qmax)
    dq = (q - zero) * scale
    return dq.reshape(N, K).to(w.dtype)


def _shrink_lp(x: torch.Tensor, beta: float, p: float) -> torch.Tensor:
    """Proximal operator of the Lp (p<1) penalty — the robust soft-threshold used by HQQ."""
    if p == 1.0:
        return torch.sign(x) * torch.clamp(x.abs() - 1.0 / beta, min=0.0)
    return torch.sign(x) * torch.clamp(
        x.abs() - (1.0 / beta) * x.abs().clamp_min(1e-12).pow(p - 1.0), min=0.0)


def fake_quant_weight_hqq(w: torch.Tensor, n_bits: int, group_size: int = 64,
                          iters: int = 20, p: float = 0.7, beta: float = 1e1,
                          kappa: float = 1.01) -> torch.Tensor:
    """Half-Quadratic Quantization (Badri & Shaji, 2023): group-wise asymmetric quant whose
    zero-point is optimized to minimize a robust Lp<1 reconstruction error (outlier-tolerant),
    solved by half-quadratic splitting. CALIBRATION-FREE (weights only). fp32 math.

    Convention (as in the hqq library): scale = 1/step, q = round(W*scale + zero)."""
    assert w.dim() == 2 and n_bits >= 2
    wf = w.detach().float()
    N, K = wf.shape
    W, gs = _reshape_groups(wf, group_size)                  # [N, G, gs]
    qmax = float(2 ** n_bits - 1)
    wmin = W.amin(dim=-1, keepdim=True)
    wmax = W.amax(dim=-1, keepdim=True)
    step = ((wmax - wmin) / qmax).clamp_min(1e-8)
    scale = 1.0 / step
    zero = -wmin * scale                                     # float zero-point (optimized)
    b = beta
    for _ in range(iters):
        Wq = torch.clamp(torch.round(W * scale + zero), 0.0, qmax)
        Wr = (Wq - zero) / scale                             # dequantized
        We = _shrink_lp(W - Wr, b, p)                        # robust error estimate
        zero = torch.mean(Wq - (W - We) * scale, dim=-1, keepdim=True)
        b *= kappa
    Wq = torch.clamp(torch.round(W * scale + zero), 0.0, qmax)
    dq = (Wq - zero) / scale
    return dq.reshape(N, K).to(w.dtype)


def fake_quant_weight(w: torch.Tensor, n_bits: int, method: str = "rtn_perchannel",
                      group_size: int = 128) -> torch.Tensor:
    """Dispatch: 'rtn_perchannel' (symmetric per-channel), 'rtn_group' (group asym),
    'hqq' (group asym + half-quadratic zero-point optimization)."""
    if method == "rtn_perchannel":
        return fake_quant_weight_per_channel(w, n_bits)
    if method == "rtn_group":
        return fake_quant_weight_group_rtn(w, n_bits, group_size)
    if method == "hqq":
        return fake_quant_weight_hqq(w, n_bits, group_size)
    raise ValueError(f"unknown quant method: {method!r}")


def weight_sqnr_db(w_orig: torch.Tensor, w_dq: torch.Tensor) -> float:
    """Signal-to-quantization-noise ratio in dB (higher = better). fp32 math."""
    x = w_orig.detach().float()
    err = x - w_dq.detach().float()
    sig = x.pow(2).sum()
    noise = err.pow(2).sum().clamp_min(1e-20)
    return float(10.0 * torch.log10(sig / noise))


# Dot-anchored substrings so that e.g. `adaln_modulation_self_attn` (which contains
# the raw substring "self_attn") is NOT matched — only `....self_attn.<proj>.weight` is.
DIT_INCLUDE_SUBSTRINGS = (".self_attn.", ".cross_attn.", ".mlp.")
DIT_REQUIRE_PREFIX = "net.blocks."
DIT_EXCLUDE_SUBSTRINGS = ("adaln", "embedder", "final_layer")  # kept in bf16


def select_dit_linear_weights(
    model: nn.Module,
    require_prefix: str = DIT_REQUIRE_PREFIX,
    include_substrings: Sequence[str] = DIT_INCLUDE_SUBSTRINGS,
    exclude_substrings: Sequence[str] = DIT_EXCLUDE_SUBSTRINGS,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Return (selected_names, excluded[(name, reason)]) over 2D weight params.

    Only 2D (matrix) parameters are considered; 1D params (norms, biases) are ignored.
    """
    selected: List[str] = []
    excluded: List[Tuple[str, str]] = []
    for name, p in model.named_parameters():
        if p.dim() != 2:
            continue
        if not name.startswith(require_prefix):
            excluded.append((name, "not-in-DiT-blocks"))
            continue
        if any(s in name for s in exclude_substrings):
            excluded.append((name, "excluded-substring"))
            continue
        if include_substrings and not any(s in name for s in include_substrings):
            excluded.append((name, "no-include-match"))
            continue
        selected.append(name)
    return selected, excluded


class WeightOnlyFakeQuantizer:
    """Back up target weights, then fake-quantize / restore them in place.

    Originals are stored on CPU to keep GPU memory flat (the model is ~4 GB in bf16;
    a second GPU copy would risk OOM on a 16 GB card).
    """

    def __init__(self, model: nn.Module, target_names: Sequence[str],
                 method: str = "rtn_perchannel", group_size: int = 128):
        pdict = dict(model.named_parameters())
        self.targets: List[Tuple[str, torch.nn.Parameter]] = []
        for n in target_names:
            assert n in pdict, f"target parameter not found in model: {n}"
            p = pdict[n]
            assert p.dim() == 2, f"target {n} is not 2D (shape {tuple(p.shape)})"
            self.targets.append((n, p))
        # CPU backups of the exact (bf16) reference weights.
        self.orig_cpu = {n: p.detach().to("cpu", copy=True) for n, p in self.targets}
        self.method = method
        self.group_size = group_size
        self.current_bits: Optional[int] = None

    @torch.no_grad()
    def set_bits(self, n_bits: Optional[int]) -> None:
        """n_bits=None restores the original bf16 weights; else fake-quant to n_bits."""
        for n, p in self.targets:
            orig = self.orig_cpu[n].to(p.device)
            if n_bits is None:
                p.data.copy_(orig)
            else:
                p.data.copy_(fake_quant_weight(orig, n_bits, self.method, self.group_size))
        self.current_bits = n_bits

    def restore(self) -> None:
        self.set_bits(None)

    @torch.no_grad()
    def sqnr_stats(self, n_bits: int) -> dict:
        """Per-layer SQNR (dB) summary for a given bit-width (does not touch the model)."""
        vals = []
        for n, _ in self.targets:
            orig = self.orig_cpu[n]
            dq = fake_quant_weight_per_channel(orig, n_bits)
            vals.append(weight_sqnr_db(orig, dq))
        t = torch.tensor(vals)
        return {
            "min": float(t.min()), "median": float(t.median()),
            "mean": float(t.mean()), "max": float(t.max()), "n_layers": len(vals),
        }

    def total_params(self) -> int:
        return int(sum(p.numel() for _, p in self.targets))


# --------------------------------------------------------------------------------------
# Self-test: validates the quant math independently of the model. Run:
#   .venv/bin/python quant/fakequant.py
# --------------------------------------------------------------------------------------
def _selftest() -> None:
    torch.manual_seed(0)
    w = (torch.randn(37, 53) * 3.0)  # fp32 [out, in]

    prev = math.inf
    for b in (8, 4, 3, 2):
        dq = fake_quant_weight_per_channel(w, b)
        assert dq.shape == w.shape and dq.dtype == w.dtype
        # (1) round-to-nearest error is bounded by scale/2 per output channel.
        qmax = 2 ** (b - 1) - 1
        scale = w.abs().amax(dim=1) / qmax
        max_err = (w - dq).abs().amax(dim=1)
        assert torch.all(max_err <= scale / 2 + 1e-5), f"error exceeds scale/2 at {b}-bit"
        # (2) SQNR strictly decreases as bits decrease.
        sqnr = weight_sqnr_db(w, dq)
        assert sqnr < prev, f"SQNR not monotonic: {b}-bit {sqnr:.2f} !< {prev:.2f}"
        prev = sqnr
        print(f"  {b}-bit: SQNR={sqnr:6.2f} dB, max|err|={float(max_err.max()):.4f}")

    # (3) zero rows stay exactly zero (no div-by-zero / NaN).
    w2 = w.clone(); w2[0] = 0.0
    dq2 = fake_quant_weight_per_channel(w2, 4)
    assert torch.all(dq2[0] == 0) and torch.isfinite(dq2).all()

    # (4) per-channel isolation: a huge outlier row must not change other rows' error.
    base = fake_quant_weight_per_channel(w, 4)
    w3 = w.clone(); w3[5] *= 1e4
    pert = fake_quant_weight_per_channel(w3, 4)
    assert torch.allclose(base[torch.arange(37) != 5], pert[torch.arange(37) != 5]), \
        "per-channel scaling leaked across output channels"

    # (5) bf16 in -> bf16 out; W8 near-lossless relative to the tensor magnitude.
    w_bf16 = w.bfloat16()
    dq_bf16 = fake_quant_weight_per_channel(w_bf16, 8)
    assert dq_bf16.dtype == torch.bfloat16
    rel = (w_bf16.float() - dq_bf16.float()).abs().mean() / w_bf16.float().abs().mean()
    assert rel < 0.01, f"W8 relative error too high: {rel:.4f}"

    # (6) group-wise RTN and HQQ beat per-channel symmetric RTN at 3-bit (higher SQNR).
    torch.manual_seed(1)
    w_big = torch.randn(128, 512) * 3.0
    w_big[:, 0] *= 30.0                              # inject per-group outliers (favor HQQ)
    sqnr_pc = weight_sqnr_db(w_big, fake_quant_weight_per_channel(w_big, 3))
    sqnr_g = weight_sqnr_db(w_big, fake_quant_weight_group_rtn(w_big, 3, 128))
    sqnr_h = weight_sqnr_db(w_big, fake_quant_weight_hqq(w_big, 3, 64))
    print(f"  W3 SQNR: per-channel={sqnr_pc:6.2f}  group128={sqnr_g:6.2f}  hqq64={sqnr_h:6.2f} dB")
    assert sqnr_g > sqnr_pc, f"group-RTN ({sqnr_g:.2f}) should beat per-channel ({sqnr_pc:.2f}) at W3"
    assert sqnr_h > sqnr_pc, f"HQQ ({sqnr_h:.2f}) should beat per-channel ({sqnr_pc:.2f}) at W3"
    assert torch.isfinite(fake_quant_weight_hqq(w_big.bfloat16(), 3, 64).float()).all()

    print("SELFTEST PASS")


if __name__ == "__main__":
    _selftest()
