"""Calibration thresholds (Sec. III and Eq. 5 of the paper).

Given development configurations with offline deviations and outcome labels,
the acceptance threshold is the largest deviation among acceptable
configurations and the rejection threshold is the smallest deviation among
degraded ones. Under the within-setting single-crossing hypothesis these are
the endpoints of the interval of thresholds consistent with the definite
development labels. Unresolved configurations set neither threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from .labels import ACCEPTABLE, DEGRADED


@dataclass(frozen=True)
class Thresholds:
    acc: Optional[float]
    rej: Optional[float]

    @property
    def valid(self) -> bool:
        """True if both thresholds exist and are ordered; otherwise the rule defers everything."""
        return self.acc is not None and self.rej is not None and self.acc < self.rej


def calibrate(development: Iterable[Tuple[float, str]]) -> Thresholds:
    """Thresholds from (deviation, label) pairs of the development set."""
    dev = list(development)
    acceptable = [d for d, lab in dev if lab == ACCEPTABLE]
    degraded = [d for d, lab in dev if lab == DEGRADED]
    return Thresholds(acc=max(acceptable) if acceptable else None,
                      rej=min(degraded) if degraded else None)


def consistent_interval(development: Iterable[Tuple[float, str]]) -> Optional[Tuple[float, float]]:
    """The interval [acc, rej) of thresholds consistent with the labels, or None if it is empty."""
    t = calibrate(development)
    return (t.acc, t.rej) if t.valid else None
