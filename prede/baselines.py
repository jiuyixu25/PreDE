"""Post hoc binary baselines of Fig. 2: they decide every candidate (100% coverage)."""
from __future__ import annotations

from .decision import ACCEPT, REJECT


def bit_width_rule(weight_bits: int, min_bits: int = 4) -> str:
    return ACCEPT if weight_bits >= min_bits else REJECT


def shared_threshold_rule(deviation: float, threshold: float = 0.009) -> str:
    return ACCEPT if deviation <= threshold else REJECT
