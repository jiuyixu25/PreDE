"""Accept / reject / defer decisions and their scoring (Sec. IV-C, Eq. 6 of the paper)."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Tuple

from .calibration import Thresholds
from .labels import ACCEPTABLE, DEGRADED, UNRESOLVED

ACCEPT = "accept"
REJECT = "reject"
DEFER = "defer"

MATCH = "match"
CONTRADICTION = "contradiction"
UNRESOLVED_OUTCOME = "unresolved"
DEFERRED = "deferred"


def decide(deviation: float, thresholds: Thresholds) -> str:
    """Accept at or below the acceptance threshold, reject at or above the rejection threshold."""
    if not thresholds.valid:
        return DEFER
    if deviation <= thresholds.acc:
        return ACCEPT
    if deviation >= thresholds.rej:
        return REJECT
    return DEFER


def score(decision: str, outcome_label: str) -> str:
    """Score an issued decision against the candidate's own closed-loop label.

    An accepted acceptable or a rejected degraded candidate is a match; an accepted
    degraded or a rejected acceptable candidate is a contradiction; an issued
    decision with an unresolved outcome is neither; deferred candidates are not scored.
    """
    if decision == DEFER:
        return DEFERRED
    if outcome_label == UNRESOLVED:
        return UNRESOLVED_OUTCOME
    if (decision, outcome_label) in {(ACCEPT, ACCEPTABLE), (REJECT, DEGRADED)}:
        return MATCH
    if (decision, outcome_label) in {(ACCEPT, DEGRADED), (REJECT, ACCEPTABLE)}:
        return CONTRADICTION
    raise ValueError(f"unknown decision/label pair {decision!r}/{outcome_label!r}")


def summarize(pairs: Iterable[Tuple[str, str]]) -> dict:
    """Aggregate (decision, outcome_label) pairs into coverage and score counts."""
    pairs = list(pairs)
    n = len(pairs)
    scores = Counter(score(d, lab) for d, lab in pairs)
    issued = n - scores[DEFERRED]
    return {
        "candidates": n,
        "issued": issued,
        "coverage": issued / n if n else float("nan"),
        "matched": scores[MATCH],
        "contradictions": scores[CONTRADICTION],
        "issued_unresolved": scores[UNRESOLVED_OUTCOME],
        "deferred": scores[DEFERRED],
        "deferred_labels": dict(Counter(lab for d, lab in pairs if d == DEFER)),
    }
