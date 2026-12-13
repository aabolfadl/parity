import subprocess
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from parity import gate
from parity.serving import container
from parity.serving.runtimes import RUNTIMES

THRESHOLDS = {"fixed": 0.5, "cost": 0.2}


def _ok(n: int) -> np.ndarray:
    return np.ones(n, dtype=bool)


def test_an_identical_answer_passes_every_check() -> None:
    ref = np.array([0.1, 0.3, 0.6, 0.9])
    proba = np.column_stack([1 - ref, ref])
    r = gate.evaluate(ref, proba, _ok(4), THRESHOLDS, expected_outputs=2)
    assert r.passed and all(r.checks.values())
    assert r.rows_moved == 0
    assert r.operating_points["cost"].flips == 0


def test_a_tiny_move_across_a_threshold_fails_the_gate_but_not_mae() -> None:
    ref = np.array([0.1, 0.2000001, 0.6, 0.9])
    served = ref.copy()
    served[1] = 0.1999999  # 2e-7 below the cost threshold: one alert lost
    r = gate.evaluate(ref, served, _ok(4), THRESHOLDS, expected_outputs=1)
    assert r.checks["smoke"] and r.checks["schema"] and r.checks["mae"]
    assert r.mean_shift == pytest.approx(-0.5e-7)  # KONTOGRAPH-sized: invisible on average
    assert not r.passed
    cost = r.operating_points["cost"]
    assert (cost.flips, cost.alerts_removed, cost.alerts_added) == (1, 1, 0)
    assert cost.alert_churn == pytest.approx(1 / 3)
    assert r.rows_changed == 1
    assert r.operating_points["fixed"].flips == 0


def test_labels_instead_of_probabilities_fail_the_schema_and_the_gate() -> None:
    ref = np.array([0.1, 0.3, 0.6, 0.9])
    labels = (ref >= 0.5).astype(float).reshape(-1, 1)  # sklearnserver without PREDICT_PROBA
    r = gate.evaluate(ref, labels, _ok(4), THRESHOLDS, expected_outputs=2)
    assert r.checks["smoke"] and not r.checks["schema"]
    assert r.operating_points["fixed"].flips == 0  # the labels are right at 0.5...
    assert r.operating_points["cost"].flips == 1  # ...and wrong at the threshold that matters
    assert not r.passed


def test_a_refused_row_is_a_failure_and_raises_no_alert() -> None:
    ref = np.array([0.9, 0.3, 0.6, 0.1])
    out = ref.reshape(-1, 1).copy()
    ok = np.array([True, False, True, True])
    out[1] = np.nan
    r = gate.evaluate(ref, out, ok, THRESHOLDS, status=np.array([200, 400, 200, 200]))
    assert r.checks["smoke"] and not r.checks["mae"] and not r.passed
    assert r.rows_failed == 1 and r.statuses == {"200": 3, "400": 1}
    assert r.operating_points["cost"].alerts_removed == 1  # the refused row was an alert
    assert r.rows_changed == 1  # refused: no decision at all


def test_cost_counts_false_positives_and_weighted_misses() -> None:
    ref = np.array([0.9, 0.3, 0.6, 0.1])
    served = np.array([0.9, 0.1, 0.6, 0.1])  # row 1, a positive, drops below 0.2
    y = np.array([1, 1, 0, 0])
    r = gate.evaluate(ref, served, _ok(4), THRESHOLDS, labels=y, cost_ratio=5)
    p = r.operating_points["cost"]
    assert (p.fp_reference, p.fn_reference, p.cost_reference) == (1, 0, 1.0)
    assert (p.fp_served, p.fn_served, p.cost_served) == (1, 1, 6.0)


def test_a_bundle_round_trips(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    b = gate.Bundle(
        row_ids=np.array([7, 3, 5]),
        X=rng.normal(size=(3, 2)),
        reference=np.array([0.1, 0.5, 0.9]),
        thresholds={"fixed": 0.5},
        feature_names=["a", "b"],
        labels=np.array([0, 1, 1]),
        expected_outputs=2,
        cost_ratio=5.0,
    )
    gate.write_bundle(b, str(tmp_path / "b"))  # a pipeline artifact path is a string
    back = gate.load_bundle(str(tmp_path / "b"))
    assert back.row_ids.tolist() == [7, 3, 5]
    np.testing.assert_array_equal(back.X, b.X)
    np.testing.assert_array_equal(back.reference, b.reference)
    assert back.labels is not None and back.labels.tolist() == [0, 1, 1]
    assert (back.thresholds, back.expected_outputs, back.cost_ratio) == ({"fixed": 0.5}, 2, 5.0)
    assert back.request == {"wire": "v2-fp64", "missing": "null"}


IMAGE = RUNTIMES["sklearnserver"].images["upstream"]


def _image_present() -> bool:
    if not container.docker_available():
        return False
    proc = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return proc.returncode == 0


@pytest.mark.docker
@pytest.mark.skipif(not _image_present(), reason=f"needs docker and {IMAGE} pulled")
@pytest.mark.parametrize("predict_proba", [True, False])
def test_the_gate_against_a_live_sklearnserver(tmp_path: Path, predict_proba: bool) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    model = make_pipeline(SimpleImputer(), LogisticRegression()).fit(X, y)
    (tmp_path / "model").mkdir()
    joblib.dump(model, tmp_path / "model" / "model.joblib")
    X_golden = X[:64]
    scores = model.predict_proba(X_golden)[:, 1]
    bundle = gate.Bundle(
        row_ids=np.arange(64),
        X=X_golden,
        reference=scores,
        thresholds={"fixed": 0.5, "cost": float(np.quantile(scores, 0.3))},
        feature_names=["a", "b", "c"],
        labels=y[:64],
        expected_outputs=2,
        cost_ratio=5.0,
    )
    env = {"PREDICT_PROBA": "true"} if predict_proba else {}
    args = RUNTIMES["sklearnserver"].args("m")
    with container.ServerContainer(IMAGE, args, env, tmp_path / "model") as server:
        server.wait_ready("m")
        report = gate.check(bundle, server.base_url, "m")
    assert report.rows_answered == 64
    if predict_proba:
        assert report.passed and all(report.checks.values()), report.to_markdown()
    else:  # sklearnserver's default: labels. It answers, so a smoke test passes.
        assert report.checks["smoke"] and not report.checks["schema"]
        assert not report.passed and report.operating_points["cost"].flips > 0
