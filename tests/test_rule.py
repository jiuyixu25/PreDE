import random

from prede import (ACCEPT, ACCEPTABLE, DEFER, DEGRADED, REJECT, UNRESOLVED, Thresholds, calibrate,
                   consistent_interval, contradictions, decide, mean_abs_component_deviation, score, summarize)


def test_thresholds_and_decisions():
    t = calibrate([(0.002, ACCEPTABLE), (0.02, ACCEPTABLE), (0.05, UNRESOLVED), (0.1, DEGRADED)])
    assert (t.acc, t.rej) == (0.02, 0.1)
    assert decide(0.02, t) == ACCEPT      # at the acceptance threshold
    assert decide(0.1, t) == REJECT       # at the rejection threshold
    assert decide(0.05, t) == DEFER


def test_missing_or_inverted_thresholds_defer_everything():
    assert decide(0.0, calibrate([(0.1, DEGRADED)])) == DEFER
    assert decide(0.0, calibrate([(0.1, ACCEPTABLE)])) == DEFER
    inverted = calibrate([(0.2, ACCEPTABLE), (0.1, DEGRADED)])
    assert not inverted.valid and decide(0.0, inverted) == DEFER
    assert consistent_interval([(0.2, ACCEPTABLE), (0.1, DEGRADED)]) is None


def test_scoring():
    assert score(ACCEPT, ACCEPTABLE) == "match"
    assert score(REJECT, DEGRADED) == "match"
    assert score(ACCEPT, DEGRADED) == "contradiction"
    assert score(REJECT, ACCEPTABLE) == "contradiction"
    assert score(ACCEPT, UNRESOLVED) == "unresolved"
    assert score(DEFER, DEGRADED) == "deferred"
    s = summarize([(ACCEPT, ACCEPTABLE), (DEFER, DEGRADED), (REJECT, UNRESOLVED)])
    assert (s["issued"], s["matched"], s["issued_unresolved"]) == (2, 1, 1)


def _world(rng, theta, n):
    """Configurations whose definite labels satisfy the single-crossing hypothesis at theta."""
    out = []
    for i in range(n):
        d = rng.uniform(0.0, 1.0)
        lab = rng.choice([ACCEPTABLE if d <= theta else DEGRADED, UNRESOLVED])
        out.append((f"q{i}", d, lab))
    return out


def test_proposition_agreement_region_no_contradiction_under_h():
    rng = random.Random(0)
    for _ in range(2000):
        theta = rng.uniform(0.1, 0.9)
        world = _world(rng, theta, 30)
        dev, held = world[:8], world[8:]
        t = calibrate([(d, lab) for _, d, lab in dev])
        if t.valid:
            assert t.acc <= theta < t.rej
        for _, d, lab in held:
            assert score(decide(d, t), lab) != "contradiction"


def test_proposition_refinement_never_enlarges_interval():
    rng = random.Random(1)
    for _ in range(2000):
        theta = rng.uniform(0.1, 0.9)
        world = _world(rng, theta, 12)
        dev = [(d, lab) for _, d, lab in world[:6]]
        before = consistent_interval(dev)
        if before is None:
            continue
        d, lab = world[6][1], world[6][2]
        after = consistent_interval(dev + [(d, lab)])
        assert after is not None and before[0] <= after[0] and after[1] <= before[1]
        strict = (lab == ACCEPTABLE and d > before[0]) or (lab == DEGRADED and d < before[1])
        assert (after != before) == strict


def test_label_ordering_counts_ties_as_contradictions():
    assert contradictions([("a", 0.1, ACCEPTABLE), ("d", 0.1, DEGRADED)]) == [("a", "d")]
    assert contradictions([("a", 0.1, ACCEPTABLE), ("d", 0.2, DEGRADED), ("u", 0.0, UNRESOLVED)]) == []


def test_deviation_statistic():
    ref = [[[0.0, 0.0], [1.0, 1.0]]]
    cand = [[[0.5, 0.0], [1.0, 2.0]]]
    assert mean_abs_component_deviation(ref, cand) == 0.375
    assert mean_abs_component_deviation(ref, cand, components=[0]) == 0.25
