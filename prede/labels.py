"""Outcome labels (Sec. IV-B, Eqs. 3-5 of the paper).

A configuration is *acceptable* if its observed loss against the matched bf16
reference is at most ``eps_a``; *degraded* if the loss is at least ``eps_r``
and exceeds ``z`` estimated standard errors of the difference between the two
success rates; and *unresolved* otherwise.

Losses are compared with exact rational arithmetic, so boundary cases such as
96/100 against 97/100 (a loss of exactly one point) are labelled
deterministically.
"""
from __future__ import annotations

import math
from fractions import Fraction

ACCEPTABLE = "acceptable"
DEGRADED = "degraded"
UNRESOLVED = "unresolved"

EPS_A = Fraction(1, 100)  # one percentage point
EPS_R = Fraction(2, 100)  # two percentage points
Z = 2.0


def observed_loss(k_ref: int, n_ref: int, k_q: int, n_q: int) -> Fraction:
    """Reference success rate minus candidate success rate, as an exact fraction."""
    _check(k_ref, n_ref)
    _check(k_q, n_q)
    return Fraction(k_ref, n_ref) - Fraction(k_q, n_q)


def two_proportion_se(k_ref: int, n_ref: int, k_q: int, n_q: int) -> float:
    """Unpooled standard error of the difference of two independent proportions."""
    p0, p1 = k_ref / n_ref, k_q / n_q
    return math.sqrt(p0 * (1.0 - p0) / n_ref + p1 * (1.0 - p1) / n_q)


def label(k_ref: int, n_ref: int, k_q: int, n_q: int,
          eps_a: Fraction = EPS_A, eps_r: Fraction = EPS_R, z: float = Z) -> str:
    """Label one configuration from success counts of the reference and the candidate."""
    eps_a, eps_r = Fraction(eps_a), Fraction(eps_r)
    if not eps_a < eps_r:
        raise ValueError("the labelling rule requires eps_a < eps_r")
    loss = observed_loss(k_ref, n_ref, k_q, n_q)
    if loss <= eps_a:
        return ACCEPTABLE
    if loss >= eps_r:
        se = two_proportion_se(k_ref, n_ref, k_q, n_q)
        if se == 0.0 or float(loss) > z * se:
            return DEGRADED
    return UNRESOLVED


def z_score(k_ref: int, n_ref: int, k_q: int, n_q: int) -> float:
    """Observed loss divided by its unpooled standard error (inf if the SE is zero)."""
    se = two_proportion_se(k_ref, n_ref, k_q, n_q)
    loss = float(observed_loss(k_ref, n_ref, k_q, n_q))
    return math.inf if se == 0.0 else loss / se


def _check(k: int, n: int) -> None:
    if not (isinstance(k, int) and isinstance(n, int)) or n <= 0 or not 0 <= k <= n:
        raise ValueError(f"invalid success count {k}/{n}")
