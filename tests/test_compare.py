"""The comparator on synthetic runs whose answers are known."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from parity import compare
from parity.serving.paths import ServingPath
from parity.workspace import Workspace

THRESHOLDS = {"fixed": 0.5, "cost": 0.2, "budget": 0.7, "cost_ratio": 5.0, "alert_rate": 0.3}


def test_wilson_matches_the_closed_form_at_zero() -> None:
    z2 = compare.Z95**2
    lo, hi = compare.wilson(0, 200)
    assert lo == 0.0
    assert hi == pytest.approx(z2 / (200 + z2))
    lo, hi = compare.wilson(200, 200)
    assert hi == 1.0
    assert lo == pytest.approx(1 - z2 / (200 + z2))
    assert all(math.isnan(x) for x in compare.wilson(0, 0))


def test_wilson_brackets_the_estimate() -> None:
    lo, hi = compare.wilson(13, 5000)
    assert lo < 13 / 5000 < hi


@pytest.mark.parametrize(
    ("path_id", "tier", "factor"),
    [
        ("upstream.proba.v1.null.b32", "implementation", None),
        ("rock.native.v2-fp64.null.b32", "implementation", None),
        ("upstream.predict.v1.null.b32", "configuration", "predict-default"),
        ("upstream.native.v2-fp32.null.b32", "configuration", "fp32"),
        ("rock.proba.v2-fp64.nan.b32", "configuration", "nan-token"),
        ("upstream.predict.v2-fp32.nan.b1", "configuration", "predict-default+fp32+nan-token"),
        ("isvc.mlserver.upstream.proba.grpc-fp64.native.b32", "implementation", None),
        ("container.kserve.rock-stable.native.grpc-fp32.native.b1", "configuration", "fp32"),
        ("container.kserve.upstream.label.v1.null.b8", "configuration", "predict-default"),
        ("container.kserve.upstream.logits.v2-fp64.null.b8", "implementation", None),
    ],
)
def test_tiers(path_id: str, tier: str, factor: str | None) -> None:
    assert compare.classify(ServingPath.parse(path_id)) == (tier, factor)


def _workspace(
    tmp_path: Path, scores: np.ndarray, dtype: str = "float64", noise: dict | None = None
) -> Workspace:
    ws = Workspace(tmp_path)
    d = ws.reference_dir("toy")
    d.mkdir(parents=True)
    n = len(scores)
    ref = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "label": np.zeros(n, dtype=int),
            "score": scores,
            "predict": (scores > 0.5).astype(int),
        }
    )
    for policy in ("fixed", "cost", "budget"):
        ref[f"decision_{policy}"] = scores >= THRESHOLDS[policy]
    ref.to_parquet(d / "m.parquet", index=False)
    (d / "m.json").write_text(json.dumps({"score_dtype": dtype, "threading_noise": noise}))
    return ws


def _sidecar(path_id: str, kind: str, n: int, datatypes: list[str] | None = None) -> dict[str, Any]:
    return {
        "path": path_id,
        "runtime": "sklearnserver",
        "image": {"digest": "sha256:x"},
        "output_kind": kind,
        "staged": {"positive_index": 1},
        "record": {"dataset": "toy", "model": "m", "n_golden": n, "thresholds": THRESHOLDS},
        "replay": {"output_datatypes": datatypes or []},
    }


def _served(scores: np.ndarray, ok: np.ndarray | None = None, proba: bool = True) -> pd.DataFrame:
    n = len(scores)
    frame = pd.DataFrame({"row_id": np.arange(n), "ok": np.ones(n, bool) if ok is None else ok})
    frame["status"] = np.where(frame["ok"], 200, 400)
    if proba:
        frame["out_0"], frame["out_1"] = 1 - scores, scores
    else:
        frame["out_0"] = scores
    return frame


SCORES = np.array([0.1, 0.19, 0.3, 0.49999999, 0.6, 0.75, 0.9, 0.2])


def test_identical_run_is_not_divergent(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    row = compare.compare_one(
        _sidecar("upstream.proba.v1.null.b32", "proba", 8), _served(SCORES), ws
    )
    assert row["tier"] == "implementation"
    assert row["rows_bit_identical"] == 8
    assert row["max_ulp"] == 0
    assert row["kendall_tau"] == 1.0
    assert row["flips_fixed"] == row["flips_cost"] == row["flips_budget"] == 0
    assert row["divergent"] is False


def test_flips_are_counted_by_direction(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    served = SCORES.copy()
    served[3] = 0.5  # crosses the fixed threshold upwards: a new alert
    served[7] = np.nextafter(0.2, 0)  # one ULP below the cost threshold: a lost alert
    row = compare.compare_one(
        _sidecar("upstream.proba.v1.null.b32", "proba", 8), _served(served), ws
    )
    assert row["rows_differing"] == 2
    assert (row["flips_fixed"], row["new_alerts_fixed"], row["lost_alerts_fixed"]) == (1, 1, 0)
    assert (row["flips_cost"], row["new_alerts_cost"], row["lost_alerts_cost"]) == (1, 0, 1)
    assert row["flips_budget"] == 0
    assert row["flip_rate_fixed"] == 1 / 8
    assert row["flip_rate_fixed_lo"] < 1 / 8 < row["flip_rate_fixed_hi"]
    assert row["divergent"] is True


def test_refused_rows_are_failures_not_agreement(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    ok = np.array([True] * 4 + [False] * 4)
    served = SCORES.copy()
    served[~ok] = np.nan
    row = compare.compare_one(
        _sidecar("upstream.proba.v1.nan.b32", "proba", 8), _served(served, ok), ws
    )
    assert (row["tier"], row["config_factor"]) == ("configuration", "nan-token")
    assert (row["rows_ok"], row["rows_failed"]) == (4, 4)
    assert row["rows_bit_identical"] == 4
    assert row["divergent"] is True


def test_float32_runs_are_measured_in_float32_ulps(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    served = SCORES.astype(np.float32)
    served[0] = np.nextafter(served[0], np.float32(1))  # one float32 ULP above the rounding
    sidecar = _sidecar("upstream.proba.v2-fp32.null.b32", "proba", 8, ["FP32"])
    row = compare.compare_one(sidecar, _served(served.astype(np.float64)), ws)
    assert row["served_dtype"] == "float32"
    assert row["max_ulp"] == 1
    assert row["config_factor"] == "fp32"


def test_forest_jitter_within_the_floor_is_not_divergent(tmp_path: Path) -> None:
    noise = {"max_ulp": 3, "rows_differing": 12}
    ws = _workspace(tmp_path, SCORES, noise=noise)
    served = SCORES.copy()
    served[2] = np.nextafter(np.nextafter(served[2], 1), 1)  # 2 ULP: inside the floor
    row = compare.compare_one(
        _sidecar("upstream.proba.v1.null.b32", "proba", 8), _served(served), ws
    )
    assert row["rows_differing"] == 1
    assert row["max_ulp"] == 2
    assert row["noise_floor_ulp"] == 3
    assert row["beyond_noise_floor"] is False
    assert row["divergent"] is False


def test_labels_measure_fidelity_and_semantics(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    labels = (SCORES > 0.5).astype(np.float64)
    row = compare.compare_one(
        _sidecar("upstream.predict.v1.null.b32", "label", 8), _served(labels, proba=False), ws
    )
    assert row["config_factor"] == "predict-default"
    assert row["label_vs_predict_rows"] == 0
    assert row["semantics_fixed"] == 0.0
    # Validated at cost (0.2): rows 0.3, 0.49999999 and 0.2 are alerts predict() does not raise.
    assert row["semantics_cost"] == 3 / 8
    assert row["divergent"] is False


def test_failed_start_is_a_divergence(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    sidecar = _sidecar("rock.proba.v1.null.b32", "proba", 8) | {"error": {"stage": "start"}}
    row = compare.compare_one(sidecar, None, ws)
    assert row["rows_ok"] == 0
    assert row["error"] == "start"
    assert row["divergent"] is True


def test_a_prefix_of_the_golden_set_is_compared_row_by_row(tmp_path: Path) -> None:
    ws = _workspace(tmp_path, SCORES)
    served = _served(SCORES).iloc[:3].reset_index(drop=True)
    row = compare.compare_one(_sidecar("upstream.proba.v1.null.b1", "proba", 8), served, ws)
    assert (row["rows"], row["rows_ok"], row["rows_bit_identical"]) == (3, 3, 3)


def _text_ws(tmp_path: Path) -> Workspace:
    ws = Workspace(tmp_path)
    d = ws.reference_dir("t")
    d.mkdir(parents=True)
    logits = np.array([[2.0, -1.0], [-0.5, 0.25], [0.1, 0.3]], dtype=np.float32).astype(np.float64)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    pd.DataFrame(
        {
            "row_id": [0, 1, 2],
            "label": ["neg", "pos", "pos"],
            "decision": ["neg", "pos", "pos"],
            "logit_neg": logits[:, 0], "logit_pos": logits[:, 1],
            "prob_neg": probs[:, 0], "prob_pos": probs[:, 1],
        }
    ).to_parquet(d / "m.parquet", index=False)  # fmt: skip
    (d / "m.json").write_text(json.dumps({"classes": ["neg", "pos"], "score_dtype": "float32"}))
    return ws


def _text_sidecar(path_id: str, kind: str) -> dict[str, Any]:
    return _sidecar(path_id, kind, 3) | {"record": {"dataset": "t", "model": "m", "task": "text"}}


def test_text_logits_labels_and_rounded_probabilities(tmp_path: Path) -> None:
    ws = _text_ws(tmp_path)
    ref = pd.read_parquet(ws.reference_dir("t") / "m.parquet")
    frame = pd.DataFrame({"row_id": [0, 1, 2], "ok": [True] * 3, "status": [200] * 3})
    exact = frame.assign(out_0=ref["logit_neg"], out_1=ref["logit_pos"])
    row = compare.compare_one(
        _text_sidecar("isvc.kserve.rock-stable.logits.v1.null.b8", "logits"), exact, ws
    )
    assert (row["rows_bit_identical"], row["max_ulp"], row["label_flips"]) == (3, 0, 0)

    labels = frame.assign(out_0=[0.0, 1.0, 0.0])  # the third row flips to "neg"
    row = compare.compare_one(
        _text_sidecar("isvc.kserve.rock-stable.label.v1.null.b8", "label"), labels, ws
    )
    assert (row["label_flips"], row["divergent"]) == (1, True)

    rounded = frame.assign(out_0=ref["prob_neg"].round(4), out_1=ref["prob_pos"].round(4))
    row = compare.compare_one(
        _text_sidecar("isvc.kserve.rock-stable.proba.v1.null.b8", "proba"), rounded, ws
    )
    assert row["rows_beyond_rounding"] == 0
    assert row["rows_differing"] == 3  # rounding alone moves every row
