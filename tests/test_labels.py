from fractions import Fraction

import pytest

from prede import ACCEPTABLE, DEGRADED, UNRESOLVED, label
from prede.labels import observed_loss, z_score


def test_exact_one_point_is_acceptable():
    # 97/100 - 96/100 is exactly one point; floating point would put it just above.
    assert observed_loss(97, 100, 96, 100) == Fraction(1, 100)
    assert label(97, 100, 96, 100) == ACCEPTABLE


def test_gain_is_acceptable():
    assert label(97, 100, 98, 100) == ACCEPTABLE


def test_between_tolerances_is_unresolved():
    assert label(196, 200, 193, 200) == UNRESOLVED  # 1.5 pp


def test_large_loss_without_evidence_is_unresolved():
    assert label(97, 100, 92, 100) == UNRESOLVED  # 5 pp, 1.56 SE


def test_degraded_needs_two_standard_errors():
    assert abs(z_score(143, 160, 130, 160) - 2.07) < 0.01
    assert label(143, 160, 130, 160) == DEGRADED
    assert label(143, 160, 132, 160) == UNRESOLVED  # 1.78 SE


def test_zero_variance_collapse_is_degraded():
    assert label(20, 20, 0, 20) == DEGRADED


def test_rejects_invalid_counts_and_tolerances():
    with pytest.raises(ValueError):
        label(101, 100, 50, 100)
    with pytest.raises(ValueError):
        label(97, 100, 96, 100, eps_a=Fraction(2, 100), eps_r=Fraction(1, 100))
