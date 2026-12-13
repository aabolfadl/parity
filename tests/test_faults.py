from math import comb

import numpy as np
import pandas as pd
import pytest

from parity import faults, gate


def _report(served: list[float], ok: list[bool] | None = None) -> gate.Report:
    ref = np.array([0.1, 0.3, 0.6, 0.9])
    answered = np.ones(4, dtype=bool) if ok is None else np.array(ok)
    out = np.where(answered, np.array(served), np.nan)
    return gate.evaluate(ref, out, answered, {"fixed": 0.5, "cost": 0.25}, expected_outputs=1)


def test_a_change_that_crosses_no_threshold_fails_only_the_exact_check() -> None:
    c = faults.caught(_report([0.1, 0.3, 0.6, 0.9 + 1e-9]))
    assert c["exact"] and not c["gate"] and not c["mae@0.0001"]


def test_a_small_move_across_a_threshold_passes_loose_mae_and_fails_the_gate() -> None:
    c = faults.caught(_report([0.1, 0.24, 0.6, 0.9]))  # 0.3 -> 0.24 crosses 0.25: MAE 0.015
    assert c["gate"] and c["mae@0.001"] and not c["smoke"] and not c["schema"]
    assert faults.caught(_report([0.1, 0.299, 0.6, 0.9]))["mae@0.01"] is False


def test_a_refused_first_row_fails_the_smoke_test() -> None:
    c = faults.caught(_report([0.1, 0.3, 0.6, 0.9], ok=[False, True, True, True]))
    assert c["smoke"] and all(c[f"mae@{t:g}"] for t in faults.TOLERANCES) and c["gate"]


@pytest.mark.parametrize(("n", "f", "m"), [(5000, 32, 446), (200, 3, 100), (1000, 1, 999)])
def test_detection_is_the_hypergeometric_chance_of_one_changed_row(n: int, f: int, m: int) -> None:
    exact = 1 - comb(n - f, m) / comb(n, m)
    assert faults.detection(n, f, m) == pytest.approx(exact, rel=1e-12)


def test_rows_for_is_the_smallest_golden_set_that_reaches_the_probability() -> None:
    m = faults.rows_for(5000, 32)
    assert faults.detection(5000, 32, m) >= 0.95 > faults.detection(5000, 32, m - 1)
    assert faults.rows_for(100, 100) == 1


def test_the_permutation_swaps_the_two_most_correlated_numeric_features() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=500)
    X = np.column_stack([rng.normal(size=500), a, a + 0.01 * rng.normal(size=500), a])
    bundle = gate.Bundle(
        row_ids=np.arange(500),
        X=X,
        reference=np.zeros(500),
        thresholds={"fixed": 0.5},
        feature_names=["n0", "a", "a_noisy", "a_cat"],
    )
    i, j = faults.similar_pair(bundle, [False, False, False, True])  # a_cat: categorical
    assert (i, j) == (1, 2)
    swapped = faults.permuted(bundle, i, j)
    assert np.array_equal(swapped.X[:, 1], X[:, 2]) and np.array_equal(swapped.X[:, 2], X[:, 1])
    assert np.array_equal(bundle.X, X)  # the validated bundle is untouched


def test_the_check_table_marks_misses_and_false_alarms() -> None:
    rows = [
        {
            "fault": "fp32",
            "rows_changed": 0,
            **{f"caught_{c}": c == "exact" for c in faults.CHECKS},
        },
        {
            "fault": "v1-null",
            "rows_changed": 3,
            **{f"caught_{c}": c == "gate" for c in faults.CHECKS},
        },
    ]
    table = faults.check_table(pd.DataFrame(rows)).set_index("decisions")
    assert table.loc["unchanged", "exact"] == "**1/1**"  # a false alarm
    assert table.loc["changed", "smoke"] == "**0/1**"  # a miss
    assert table.loc["changed", "gate"] == "1/1"
