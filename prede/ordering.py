"""Label-ordering check for the single-crossing hypothesis H (Sec. III).

An acceptable configuration whose deviation is greater than or equal to that of
a degraded configuration in the same setting contradicts H. Unresolved
configurations impose no constraint.
"""
from __future__ import annotations

from typing import Hashable, Iterable, List, Tuple

from .labels import ACCEPTABLE, DEGRADED


def contradictions(items: Iterable[Tuple[Hashable, float, str]]) -> List[Tuple[Hashable, Hashable]]:
    """Return (acceptable_name, degraded_name) pairs with dev_acceptable >= dev_degraded."""
    items = list(items)
    acc = [(n, d) for n, d, lab in items if lab == ACCEPTABLE]
    deg = [(n, d) for n, d, lab in items if lab == DEGRADED]
    return [(na, nd) for na, da in acc for nd, dd in deg if da >= dd]
