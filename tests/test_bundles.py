import numpy as np
import pandas as pd

from parity import gate
from parity.bundles import served_report


def _bundle(reference: list[float], labels: list[int] | None = None) -> gate.Bundle:
    n = len(reference)
    return gate.Bundle(
        row_ids=np.arange(n) + 10,
        X=np.zeros((n, 1)),
        reference=np.asarray(reference),
        thresholds={"fixed": 0.5, "cost": 0.2},
        feature_names=["x"],
        labels=None if labels is None else np.asarray(labels),
        expected_outputs=2,
        cost_ratio=5.0,
        meta={"dataset": "toy", "model": "lr"},
    )


def _served(row_ids: list[int], positive: list[float], ok: list[bool]) -> pd.DataFrame:
    p = np.asarray(positive)
    # out_1 holds P(positive); the column order on disk is not the output order
    return pd.DataFrame(
        {
            "row_id": row_ids,
            "ok": ok,
            "status": [200 if o else 400 for o in ok],
            "out_1": p,
            "out_0": 1 - p,
        }
    )


def test_a_run_in_another_row_order_is_aligned_to_the_reference() -> None:
    bundle = _bundle([0.1, 0.3, 0.6, 0.9], labels=[0, 0, 1, 1])
    frame = _served([13, 11, 12, 10], [0.9, 0.3, 0.6, 0.1], [True] * 4)
    r = served_report(bundle, {"path": "upstream/default"}, frame)
    assert r.passed and r.rows_moved == 0
    assert r.meta["path"] == "upstream/default" and r.meta["dataset"] == "toy"


def test_a_refused_batch_is_reported_with_its_first_error() -> None:
    bundle = _bundle([0.1, 0.3, 0.6, 0.9], labels=[0, 1, 1, 1])
    frame = _served([10, 11, 12, 13], [0.1, np.nan, 0.6, 0.9], [True, False, True, True])
    sidecar = {"path": "upstream/v1", "replay": {"first_error": {"400": "Out of range float"}}}
    r = served_report(bundle, sidecar, frame)
    assert not r.passed and r.rows_failed == 1
    assert r.first_error == "Out of range float"
    cost = r.operating_points["cost"]
    assert (cost.flips, cost.alerts_removed) == (1, 1)
    assert (cost.fn_reference, cost.fn_served) == (0, 1)


def test_a_tolerance_lets_a_known_flip_through() -> None:
    bundle = _bundle([0.1, 0.2000001, 0.6, 0.9])
    frame = _served([10, 11, 12, 13], [0.1, 0.1999999, 0.6, 0.9], [True] * 4)
    sidecar = {"path": "p"}
    assert not served_report(bundle, sidecar, frame).passed
    assert served_report(bundle, sidecar, frame, gate.Tolerance(max_flips=1)).passed


def test_schema_expects_what_the_deployment_was_asked_for() -> None:
    bundle = _bundle([0.1, 0.3, 0.6, 0.9])
    bundle.expected_outputs = 1  # an XGBoost model: xgbserver returns one score per row...
    frame = _served([10, 11, 12, 13], [0.1, 0.3, 0.6, 0.9], [True] * 4)
    proba = {"path": "isvc.mlserver.upstream.proba", "output_kind": "proba"}
    assert served_report(bundle, proba, frame).checks["schema"]  # ...MLServer, asked, two
    native = {"path": "container.kserve.upstream.native", "output_kind": "score"}
    assert not served_report(bundle, native, frame).checks["schema"]
