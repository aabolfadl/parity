"""Bundles from a team's own golden rows: ``gate.bundle_from_table`` and ``parity gate bundle``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from parity import gate
from parity.cli import _thresholds, app


@pytest.fixture
def golden() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(40, 3)), columns=pd.Index(["a", "b", "c"]))
    frame.loc[3, "b"] = np.nan
    frame["y"] = (frame["a"] > 0).astype(int)
    frame["id"] = np.arange(100, 140)
    return frame


def test_features_default_to_every_other_column(golden: pd.DataFrame) -> None:
    b = gate.bundle_from_table(
        golden, np.linspace(0, 1, 40), {"cost": 0.3}, label="y", row_id="id", cost_ratio=5.0
    )
    assert b.feature_names == ["a", "b", "c"]
    assert b.row_ids.tolist() == list(range(100, 140))
    assert b.labels is not None and bool(np.isin(b.labels, [0, 1]).all())
    assert np.isnan(b.X[3, 1])
    assert b.request == {"wire": "v2-fp64", "missing": "null"}


def test_round_trip(golden: pd.DataFrame, tmp_path: Path) -> None:
    b = gate.bundle_from_table(golden, np.linspace(0, 1, 40), {"fixed": 0.5}, label="y")
    back = gate.load_bundle(gate.write_bundle(b, tmp_path / "bundle"))
    np.testing.assert_array_equal(back.reference, b.reference)
    np.testing.assert_array_equal(back.X, b.X)
    assert back.thresholds == {"fixed": 0.5}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"features": ["a", "zzz"]}, "not in the golden table"),
        ({"cost_ratio": 5.0}, "needs labels"),
        ({"thresholds": {}}, "at least one threshold"),
    ],
)
def test_refuses_what_a_gate_cannot_use(
    golden: pd.DataFrame, change: dict[str, object], message: str
) -> None:
    kwargs: dict[str, object] = {"thresholds": {"fixed": 0.5}, **change}
    thresholds = kwargs.pop("thresholds")
    with pytest.raises(ValueError, match=message):
        gate.bundle_from_table(golden, np.zeros(40), thresholds, **kwargs)  # type: ignore[arg-type]


def test_text_features_and_odd_labels_are_refused(golden: pd.DataFrame) -> None:
    text = golden.assign(c=["x"] * 40)
    with pytest.raises(ValueError, match="numeric tensor"):
        gate.bundle_from_table(text, np.zeros(40), {"fixed": 0.5})
    odd = golden.assign(y=["yes"] * 40)
    with pytest.raises(ValueError, match="0/1"):
        gate.bundle_from_table(odd, np.zeros(40), {"fixed": 0.5}, label="y")


def test_threshold_options() -> None:
    assert _thresholds(None) == {"fixed": 0.5}
    assert _thresholds(["cost=0.21", "0.4"]) == {"cost": 0.21, "t2": 0.4}


def test_cli_with_a_scores_column(golden: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "golden.csv"
    golden.assign(score=np.linspace(0, 1, 40)).to_csv(path, index=False)
    result = CliRunner().invoke(
        app,
        [
            "gate", "bundle", str(path), "-o", str(tmp_path / "b"), "--scores", "score",
            "--label", "y", "--id", "id", "--threshold", "cost=0.3", "--cost-ratio", "5",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    b = gate.load_bundle(tmp_path / "b")
    assert b.feature_names == ["a", "b", "c"]
    assert b.thresholds == {"cost": 0.3}
    assert b.cost_ratio == 5.0


def test_cli_with_an_mlflow_model(golden: pd.DataFrame, tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    from sklearn.linear_model import LogisticRegression

    X = golden[["a", "b", "c"]].fillna(0.0)
    model = LogisticRegression().fit(X, golden["y"])
    mlflow.sklearn.save_model(model, tmp_path / "model", serialization_format="cloudpickle")
    rows = golden.assign(b=golden["b"].fillna(0.0))
    rows.to_parquet(tmp_path / "golden.parquet", index=False)
    result = CliRunner().invoke(
        app,
        [
            "gate", "bundle", str(tmp_path / "golden.parquet"), "-o", str(tmp_path / "b"),
            "--model", str(tmp_path / "model"), "--label", "y", "--id", "id",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    b = gate.load_bundle(tmp_path / "b")
    # Score exactly what the command read: another memory layout of the same rows can move a
    # logistic regression's scores by an ULP.
    read = pd.read_parquet(tmp_path / "golden.parquet")[["a", "b", "c"]].astype("float64")
    np.testing.assert_array_equal(b.reference, model.predict_proba(read)[:, 1])
    assert b.expected_outputs == 2
    assert b.thresholds == {"fixed": 0.5}


def test_cli_needs_one_source_of_scores(golden: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "golden.csv"
    golden.to_csv(path, index=False)
    result = CliRunner().invoke(app, ["gate", "bundle", str(path), "-o", str(tmp_path / "b")])
    assert result.exit_code != 0
