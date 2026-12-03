"""The comparator: every served run against the reference, row by row.

Every run belongs to one of two tiers (docs/design.md, "What counts as a divergence"):

  implementation   a faithful request: scores asked for (PREDICT_PROBA on, or a server that
                   always returns them), float64 inputs (V1 or V2 FP64), missing values as
                   null. A difference here comes from the image, its libraries or the
                   transport. RQ1's headline counts only this tier.
  configuration    a request or deployment setting changes what the model computes or returns:
                   sklearnserver's default predict() (``config_factor = predict-default``), a
                   V2 tensor declared FP32 (``fp32``), a missing value written as NaN
                   (``nan-token``). Reported in their own tables and reused as RQ4 faults.

For a run that returns scores:

  score level     rows bit-identical to the reference; the largest difference in ULPs (units in
                  the last place) counted in the served precision (float32 for XGBoost, and for
                  any run whose V2 response declares FP32); the largest absolute and relative
                  difference; Kendall's tau
  decision level  at each frozen operating point (fixed 0.5, cost-optimal, alert budget): flips,
                  their direction (new vs lost alerts), and the flip rate with a Wilson 95%
                  interval
  noise floor     a random forest jitters between identical calls with its pickled n_jobs
                  (reference.threading_noise, 50 calls). A served forest runs that way too, so a
                  score difference within the measured jitter is not a divergence

For a run that returns labels (sklearnserver's default):

  fidelity        rows whose label differs from the reference's own ``predict()``
  semantics       rows whose label differs from the validated decision at each operating point

Rows the server refused count as failures, never as agreement.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import kendalltau

from parity import numerics
from parity.serving.paths import ServingPath
from parity.thresholds import POLICIES, decide
from parity.workspace import Workspace

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At k = 0 (k = n) the lower (upper) bound is exactly 0 (1); don't leave rounding residue.
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (lo, hi)


def classify(path: ServingPath) -> tuple[str, str | None]:
    """(tier, configuration factors joined by '+') of a serving path."""
    factors = [
        name
        for name, applies in (
            # a class instead of scores: sklearnserver's predict(), huggingfaceserver's label
            ("predict-default", path.method in ("predict", "label")),
            ("fp32", path.request.datatype == "FP32"),
            ("nan-token", path.request.missing == "nan"),
        )
        if applies
    ]
    if factors:
        return "configuration", "+".join(factors)
    return "implementation", None


def served_runs(ws: Workspace) -> Iterator[tuple[dict[str, Any], Path | None]]:
    """Every served sidecar, with its parquet when the run produced one."""
    root = ws.root / "served"
    if not root.exists():
        return
    for sidecar in sorted(root.glob("*/*/*.json")):
        parquet = sidecar.with_suffix(".parquet")
        yield json.loads(sidecar.read_text()), parquet if parquet.exists() else None


def served_values(sidecar: dict[str, Any], frame: pd.DataFrame) -> NDArray[np.float64]:
    """P(positive) for score runs, the label for label runs."""
    kind = sidecar["output_kind"]
    if kind == "proba":
        return frame[f"out_{sidecar['staged']['positive_index']}"].to_numpy(dtype=np.float64)
    if kind in ("score", "label"):
        return frame["out_0"].to_numpy(dtype=np.float64)
    raise ValueError(f"unknown output kind {kind!r}")


def served_dtype(sidecar: dict[str, Any], reference_dtype: str) -> str:
    """The precision the server computed in: its declared V2 datatype, else the reference's."""
    declared = (sidecar.get("replay") or {}).get("output_datatypes") or []
    if declared == ["FP32"]:
        return "float32"
    return reference_dtype


def max_ulp(served: NDArray[np.float64], reference: NDArray[np.float64], dtype: str) -> int:
    """Largest ULP distance, counted in ``dtype`` (the reference is rounded to it first)."""
    if served.size == 0:
        return 0
    if dtype == "float32":
        if not np.array_equal(served.astype(np.float32).astype(np.float64), served):
            raise ValueError("served values are not float32")
        return int(
            numerics.ulp_distance(served.astype(np.float32), reference.astype(np.float32)).max()
        )
    return int(numerics.ulp_distance(served, reference).max())


def _base(sidecar: dict[str, Any]) -> dict[str, Any]:
    path = ServingPath.parse(sidecar["path"])
    tier, factor = classify(path)
    rec = sidecar["record"]
    return {
        "dataset": rec["dataset"],
        "model": rec["model"],
        "runtime": sidecar["runtime"],
        "deployment": path.deployment,
        "server": path.server,
        "source": path.source,
        "method": path.method,
        "wire": path.request.wire,
        "missing": path.request.missing,
        "batch_size": path.request.batch_size,
        "rows_limit": path.rows,
        "tier": tier,
        "config_factor": factor,
        "path": sidecar["path"],
        "image_digest": sidecar["image"]["digest"],
        "output_kind": sidecar["output_kind"],
    }


def _decisions(
    row: dict[str, Any],
    served: NDArray[np.float64],
    reference: NDArray[np.float64],
    thresholds: dict[str, float],
) -> None:
    n = len(served)
    for policy in POLICIES:
        t = thresholds[policy]
        validated, now = decide(reference, t), decide(served, t)
        k = int((validated != now).sum())
        lo, hi = wilson(k, n)
        row[f"flips_{policy}"] = k
        row[f"new_alerts_{policy}"] = int((now & ~validated).sum())
        row[f"lost_alerts_{policy}"] = int((~now & validated).sum())
        row[f"flip_rate_{policy}"] = k / n
        row[f"flip_rate_{policy}_lo"] = lo
        row[f"flip_rate_{policy}_hi"] = hi


def compare_text(
    row: dict[str, Any], sidecar: dict[str, Any], frame: pd.DataFrame, ws: Workspace
) -> dict[str, Any]:
    """A text classifier's run against its reference (one example per forward pass).

    label   served class vs the reference's argmax
    logits  bit-identical rows, largest float32 ULP distance, argmax flips
    proba   huggingfaceserver rounds probabilities to four decimals, so besides the raw
            difference the comparator counts rows *not* explained by that rounding
    """
    rec = sidecar["record"]
    ref_dir = ws.reference_dir(rec["dataset"])
    ref = pd.read_parquet(ref_dir / f"{rec['model']}.parquet")
    classes: list[str] = json.loads((ref_dir / f"{rec['model']}.json").read_text())["classes"]
    idx = pd.Index(ref["row_id"]).get_indexer(frame["row_id"])
    if (idx < 0).any():
        raise ValueError(f"{sidecar['path']} {rec['dataset']}: unknown row ids")
    ref = ref.iloc[idx].reset_index(drop=True)
    ok = frame["ok"].to_numpy(dtype=bool)
    n_ok = int(ok.sum())
    row.update(rows=len(frame), rows_ok=n_ok, rows_failed=len(frame) - n_ok)
    if n_ok == 0:
        row["divergent"] = True
        return row
    expected = ref["decision"].to_numpy()[ok]
    out = frame[[c for c in frame.columns if c.startswith("out_")]].to_numpy(np.float64)[ok]
    if sidecar["output_kind"] == "label":
        served = np.array([classes[int(i)] for i in out[:, 0]])
        flips = int((served != expected).sum())
        row.update(label_vs_predict_rows=flips, label_flips=flips, divergent=flips > 0)
        return row
    column = "logit" if sidecar["output_kind"] == "logits" else "prob"
    reference = ref[[f"{column}_{c}" for c in classes]].to_numpy(np.float64)[ok]
    equal = (out.view(np.uint64) == reference.view(np.uint64)).all(axis=1)
    flips = int((np.array(classes)[out.argmax(axis=1)] != expected).sum())
    row.update(
        rows_bit_identical=int(equal.sum()),
        rows_differing=int((~equal).sum()),
        max_abs_diff=float(np.abs(out - reference).max()),
        label_flips=flips,
        flips_fixed=flips,
    )
    if column == "logit":
        ulps = numerics.ulp_distance(out.astype(np.float32), reference.astype(np.float32))
        row.update(served_dtype="float32", max_ulp=int(ulps.max()))
    else:
        rounded = np.round(reference, 4)
        row["rows_beyond_rounding"] = int((np.abs(out - rounded) > 1e-12).any(axis=1).sum())
    row["divergent"] = flips > 0 or row["rows_differing"] > 0
    return row


def compare_one(
    sidecar: dict[str, Any], frame: pd.DataFrame | None, ws: Workspace
) -> dict[str, Any]:
    row = _base(sidecar)
    rec = sidecar["record"]
    if frame is not None and rec.get("task") == "text":
        return compare_text(row, sidecar, frame, ws)
    if frame is None:
        row.update(rows=rec["n_golden"], rows_ok=0, rows_failed=rec["n_golden"])
        row.update(error=sidecar["error"]["stage"], divergent=True)
        return row

    ref_dir = ws.reference_dir(rec["dataset"])
    ref = pd.read_parquet(ref_dir / f"{rec['model']}.parquet")
    ref_meta = json.loads((ref_dir / f"{rec['model']}.json").read_text())
    # A served run may cover only a prefix of the golden set (``parity serve --rows``).
    idx = pd.Index(ref["row_id"]).get_indexer(frame["row_id"])
    if (idx < 0).any():
        raise ValueError(f"{sidecar['path']} {rec['dataset']}/{rec['model']}: unknown row ids")
    ref = ref.iloc[idx].reset_index(drop=True)

    ok = frame["ok"].to_numpy(dtype=bool)
    n_ok = int(ok.sum())
    row.update(rows=len(frame), rows_ok=n_ok, rows_failed=len(frame) - n_ok)
    if n_ok == 0:
        row["divergent"] = True
        return row
    served = served_values(sidecar, frame)[ok]
    thresholds: dict[str, float] = rec["thresholds"]

    if sidecar["output_kind"] == "label":
        labels = served.astype(np.int64)
        mismatched = int((labels != ref["predict"].to_numpy()[ok]).sum())
        row["label_vs_predict_rows"] = mismatched
        for policy in POLICIES:
            validated = ref[f"decision_{policy}"].to_numpy()[ok]
            k = int(((labels == 1) != validated).sum())
            lo, hi = wilson(k, n_ok)
            row[f"semantics_{policy}"] = k / n_ok
            row[f"semantics_{policy}_lo"] = lo
            row[f"semantics_{policy}_hi"] = hi
        row["divergent"] = mismatched > 0 or n_ok < len(frame)
        return row

    reference = ref["score"].to_numpy(dtype=np.float64)[ok]
    dtype = served_dtype(sidecar, ref_meta["score_dtype"])
    equal = served.view(np.uint64) == reference.view(np.uint64)
    diff = np.abs(served - reference)
    nonzero = np.abs(reference) > 0
    noise = ref_meta.get("threading_noise") or {}
    ulps = max_ulp(served, reference, dtype)
    floor = int(noise.get("max_ulp") or 0)
    row.update(
        served_dtype=dtype,
        rows_bit_identical=int(equal.sum()),
        rows_differing=int((~equal).sum()),
        max_ulp=ulps,
        max_abs_diff=float(diff.max()),
        max_rel_diff=float((diff[nonzero] / np.abs(reference[nonzero])).max())
        if nonzero.any()
        else 0.0,
        kendall_tau=1.0 if equal.all() else float(np.asarray(kendalltau(served, reference))[0]),
        noise_floor_ulp=floor if noise else None,
        noise_floor_rows=noise.get("rows_differing"),
    )
    _decisions(row, served, reference, thresholds)
    flips = sum(row[f"flips_{p}"] for p in POLICIES)
    row["beyond_noise_floor"] = ulps > floor
    row["divergent"] = row["beyond_noise_floor"] or flips > 0 or n_ok < len(frame)
    return row


def run(ws: Workspace) -> pd.DataFrame:
    rows = [
        compare_one(sidecar, None if p is None else pd.read_parquet(p), ws)
        for sidecar, p in served_runs(ws)
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    keys = ["dataset", "model", "source", "method", "wire", "missing", "batch_size"]
    return frame.sort_values(keys, kind="stable").reset_index(drop=True)


def images_agree(ws: Workspace) -> pd.DataFrame:
    """Each Canonical build against the upstream image on an otherwise identical path: are the
    served outputs bit-identical?"""
    runs: dict[tuple[str, str, str], dict[str, NDArray[np.float64]]] = {}
    for sidecar, parquet in served_runs(ws):
        if parquet is None:
            continue
        path = ServingPath.parse(sidecar["path"])
        frame = pd.read_parquet(parquet)
        outputs = frame[[c for c in frame.columns if c.startswith("out_")]].to_numpy(
            dtype=np.float64
        )
        outputs[~frame["ok"].to_numpy(dtype=bool)] = np.nan
        tail = f".r{path.rows}" if path.rows is not None else ""
        rest = f"{path.deployment}.{path.server}.{path.method}.{path.request.id}{tail}"
        key = (rest, sidecar["record"]["dataset"], sidecar["record"]["model"])
        runs.setdefault(key, {})[path.source] = outputs
    rows: list[dict[str, Any]] = []
    for (rest, dataset, model), by_source in sorted(runs.items()):
        if "upstream" not in by_source:
            continue
        up = by_source["upstream"]
        for build in ("rock", "rock-stable"):
            if build not in by_source:
                continue
            other = by_source[build]
            up_ok, other_ok = ~np.isnan(up).any(axis=1), ~np.isnan(other).any(axis=1)
            both = up_ok & other_ok
            if up.shape != other.shape:
                same = np.zeros(int(both.sum()), dtype=bool)
                max_abs = None
            else:
                same = (up[both].view(np.uint64) == other[both].view(np.uint64)).all(axis=1)
                max_abs = float(np.abs(up[both] - other[both]).max()) if both.any() else None
            deployment, server, method = rest.split(".")[:3]
            rows.append(
                {
                    "path": rest,
                    "deployment": deployment,
                    "server": server,
                    "method": method,
                    "build": build,
                    "dataset": dataset,
                    "model": model,
                    "rows_compared": int(both.sum()),
                    "rows_bit_identical": int(same.sum()),
                    "max_abs_diff": max_abs,
                    "failed_upstream_only": int((~up_ok & other_ok).sum()),
                    "failed_build_only": int((up_ok & ~other_ok).sum()),
                }
            )
    return pd.DataFrame(rows)
