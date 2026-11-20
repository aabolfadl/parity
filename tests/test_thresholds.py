import math

import numpy as np
import pytest

from parity import thresholds


def brute_force_cost(scores: np.ndarray, y: np.ndarray, ratio: float) -> float:
    """Try every candidate threshold explicitly; ties go to the higher threshold."""
    candidates = [*sorted(set(scores.tolist())), math.inf]
    best_t, best_cost = math.inf, math.inf
    for t in candidates:
        flagged = scores >= t
        cost = np.sum(flagged & (y == 0)) + ratio * np.sum(~flagged & (y == 1))
        if cost < best_cost or (cost == best_cost and t > best_t):
            best_t, best_cost = t, cost
    return best_t


def test_cost_optimal_small_example() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.2])
    y = np.array([1, 0, 1, 0])
    # ratio 1: thresholds 0.9 and 0.7 both cost 1; the higher one wins.
    assert thresholds.cost_optimal(scores, y, 1.0) == 0.9
    # ratio 5: missing a positive is expensive, so flag down to 0.7 (cost 1).
    assert thresholds.cost_optimal(scores, y, 5.0) == 0.7


def test_cost_optimal_never_cuts_inside_a_tie() -> None:
    scores = np.array([0.5, 0.5, 0.1])
    y = np.array([1, 0, 0])
    # Flagging the 0.5 pair costs 1 (one FP), flagging nothing costs 1 (one FN): flag nothing.
    assert thresholds.cost_optimal(scores, y, 1.0) == math.inf


@pytest.mark.parametrize("ratio", [0.5, 1.0, 5.0, 20.0])
def test_cost_optimal_matches_brute_force(ratio: float) -> None:
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(5, 60))
        # Round to create ties on purpose.
        scores = np.round(rng.random(n), 2)
        y = (rng.random(n) < 0.3).astype(int)
        assert thresholds.cost_optimal(scores, y, ratio) == brute_force_cost(scores, y, ratio)


def test_budget_is_kth_highest_score() -> None:
    scores = np.arange(10) / 10  # 0.0 .. 0.9
    assert thresholds.budget(scores, 0.2) == 0.8  # k = 2
    assert thresholds.budget(scores, 0.001) == 0.9  # k is at least 1
    assert thresholds.decide(scores, thresholds.budget(scores, 0.2)).sum() == 2


def test_decide_flags_at_or_above() -> None:
    scores = np.array([0.49999999999999994, 0.5, 0.5000000000000001], dtype=np.float64)
    assert thresholds.decide(scores, 0.5).tolist() == [False, True, True]


def test_float32_scores_are_compared_exactly() -> None:
    s32 = np.array([0.1], dtype=np.float32)  # 0.100000001490116...
    t = float(s32.astype(np.float64)[0])
    assert thresholds.decide(s32, t).tolist() == [True]
    assert thresholds.decide(s32, np.nextafter(t, 1.0)).tolist() == [False]


def test_choose_records_inputs() -> None:
    rng = np.random.default_rng(0)
    scores, y = rng.random(200), (rng.random(200) < 0.2).astype(int)
    th = thresholds.choose(scores, y, cost_ratio=5.0, alert_rate=0.1)
    assert th.fixed == 0.5
    assert th.cost_ratio == 5.0
    assert th.alert_rate == 0.1
    assert set(th.as_dict()) == set(thresholds.POLICIES)
