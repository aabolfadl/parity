import numpy as np
import pandas as pd
import pytest

from parity import consequence, gate


def _row(**kw: object) -> dict[str, object]:
    return {"rows": 100, "case": None, "config_factor": None, **kw}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (_row(rows=0), "unloadable"),
        (_row(case="environment: the model can't be loaded (AttributeError: ...)"), "unloadable"),
        (
            _row(case="transport: the server refuses some bodies", config_factor="nan-token"),
            "refused",
        ),
        (_row(config_factor="predict-default+fp32"), "labels"),
        (_row(case="environment: mlserver image (scikit-learn 1.4.1.post1)"), "mlserver"),
        (_row(case="transport: V1 null becomes None, which imputers don't ..."), "v1-null"),
        (_row(case="transport: an FP32 tensor rounds every feature", config_factor="fp32"), "fp32"),
        (_row(case="batch: batch size 1 (the model library's own numerics)"), "batch-1"),
        (_row(case="none: within the forest's own thread jitter"), "none"),
        (_row(case=float("nan"), config_factor=float("nan")), "none"),
    ],
)
def test_each_run_gets_the_fault_a_team_would_name(row: dict[str, object], expected: str) -> None:
    assert consequence.fault(row) == expected


def test_a_dearer_missed_positive_lowers_the_cost_optimal_threshold() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.2).astype(np.int8)
    scores = np.clip(0.3 * y + rng.normal(0.3, 0.15, size=2000), 0, 1)
    sweep = consequence.cost_thresholds(scores, y, consequence.COST_RATIOS)
    ts = [sweep[r] for r in consequence.COST_RATIOS]
    assert ts == sorted(ts, reverse=True)


def test_the_sweep_judges_each_ratio_once_and_keeps_the_frozen_points() -> None:
    ref = np.array([0.05, 0.15, 0.25, 0.45, 0.55, 0.95])
    served = ref.copy()
    served[2] = 0.19  # crosses 0.2, the threshold at r = 10, and nothing else
    bundle = gate.Bundle(
        row_ids=np.arange(6),
        X=np.zeros((6, 1)),
        reference=ref,
        thresholds={"fixed": 0.5, "cost": 0.4, "budget": 0.5},
        feature_names=["x"],
        labels=np.array([0, 0, 1, 1, 1, 1]),
        expected_outputs=1,
        cost_ratio=5.0,
    )
    frame = pd.DataFrame(
        {"row_id": np.arange(6), "ok": True, "status": 200, "out_0": served}
    )
    report, rows = consequence.judge(bundle, {5.0: 0.4, 10.0: 0.2}, {"path": "p"}, frame)
    points = [(r["point"], r["cost_ratio"], r["frozen"], r["flips"]) for r in rows]
    assert points == [
        ("fixed", 5.0, True, 0),
        ("cost", 5.0, True, 0),
        ("budget", 5.0, True, 0),
        ("cost", 10.0, False, 1),
    ]
    assert report.passed  # the frozen operating points don't see it...
    assert rows[-1]["fn_served"] == rows[-1]["fn_reference"] + 1  # ...a team at r = 10 would


def test_a_rebuilt_calibration_split_must_give_the_frozen_thresholds() -> None:
    from parity.thresholds import Thresholds
    from parity.workspace import ModelRecord

    scores = np.array([0.1, 0.2, 0.7, 0.9])
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    record = ModelRecord.model_construct(
        dataset="toy",
        model="lr",
        thresholds=Thresholds(fixed=0.5, cost=0.7, budget=0.9, cost_ratio=5.0, alert_rate=0.25),
    )
    consequence._check(record, scores, y)
    with pytest.raises(consequence.CalibrationError):
        consequence._check(record, scores * 0.99, y)
