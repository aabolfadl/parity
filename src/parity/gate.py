"""The fidelity gate: does the served model make the decisions the validated model made?

A gate runs after a model is deployed and before it is promoted. It replays the golden set the
model was validated on through the endpoint, the way a client will call it, and compares the
served answers with the scores recorded at validation time, at every operating point the team
acts on. It fails if any decision differs (or more than a tolerance), or if any row is refused.

What a gate needs travels as a *bundle*, written once by the validation step and logged next to
the model (``parity.gate.write_bundle``; ``log_bundle`` puts it in the MLflow run):

    golden.parquet    row_id, label (optional), the features in the model's column order
    reference.parquet row_id, score: P(positive) (or the model's score) from the validated model
    fidelity.json     thresholds per operating point, the request encoding, the expected outputs

The gate also reports what the checks teams usually run would have said about the same
deployment, so a report shows what each one misses:

    smoke      the first request is answered (HTTP 200, a decodable body)
    schema     that answer has the expected outputs per row, all finite numbers
    mae        the mean absolute score difference is within a tolerance (1e-3 by default)
    decisions  the gate: no decision differs at any operating point, and no row is refused

``evaluate`` is pure (reference, served outputs, thresholds in; a report out), so the same code
judges a live endpoint (``check``) and a recorded serving run (RQ3, RQ4).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from parity.thresholds import decide

__all__ = [
    "BUNDLE_VERSION",
    "Bundle",
    "Report",
    "Tolerance",
    "bundle_from_table",
    "check",
    "evaluate",
    "load_bundle",
    "log_bundle",
    "positive_scores",
    "write_bundle",
]

BUNDLE_VERSION = 1
CHECKS = ("smoke", "schema", "mae", "decisions")


@dataclass(frozen=True)
class Tolerance:
    """How much disagreement the gate accepts. The defaults accept none."""

    max_flips: int = 0  # decisions allowed to differ, per operating point
    max_failed_rows: int = 0  # rows the server may refuse
    mae: float = 1e-3  # the baseline check's tolerance (not the gate's)


@dataclass
class OperatingPoint:
    threshold: float
    flips: int  # rows whose decision differs (a refused row counts, as "no alert")
    alerts_reference: int
    alerts_served: int
    alerts_added: int
    alerts_removed: int
    alert_churn: float | None  # (added + removed) / reference alerts
    # With labels only. A refused row raises no alert (the client fails open).
    cost_ratio: float | None = None
    cost_reference: float | None = None  # FP + ratio * FN
    cost_served: float | None = None
    fn_reference: int | None = None
    fn_served: int | None = None
    fp_reference: int | None = None
    fp_served: int | None = None


@dataclass
class Report:
    rows: int
    rows_answered: int
    rows_failed: int
    statuses: dict[str, int]
    outputs_per_row: int
    expected_outputs: int | None
    rows_moved: int  # answered rows whose score differs at all
    max_abs: float | None
    mae: float | None
    mean_shift: float | None  # mean of (served - validated): how far the scores drifted as a whole
    operating_points: dict[str, OperatingPoint]
    checks: dict[str, bool]  # True = the check passes
    passed: bool  # the gate's verdict: the decisions check
    first_error: str | None = None
    # Rows decided differently at some operating point, or refused: what a golden set of any
    # size has to include one of, for the gate to see the fault.
    rows_changed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        verdict = "**PASS**" if self.passed else "**FAIL**"
        lines = [
            f"Fidelity gate: {verdict}. {self.rows:,} golden rows, {self.rows_answered:,} "
            f"answered, {self.rows_failed:,} refused; {self.rows_changed:,} would not get the "
            "validated decision.",
            "",
            "| operating point | threshold | decisions flipped | alerts (validated → served) "
            "| alert churn |",
            "|---|---|---|---|---|",
        ]
        costed = any(p.cost_reference is not None for p in self.operating_points.values())
        if costed:
            lines[-2] += " cost, FP + r·FN (validated → served) |"
            lines[-1] += "---|"
        for name, p in self.operating_points.items():
            churn = "-" if p.alert_churn is None else f"{p.alert_churn:.1%}"
            row = (
                f"| {name} | {p.threshold:.6g} | {p.flips:,} | "
                f"{p.alerts_reference:,} → {p.alerts_served:,} | {churn} |"
            )
            if costed:
                row += f" {_cost(p)} |"
            lines.append(row)
        mae = "-" if self.mae is None else f"{self.mae:.3g}"
        max_abs = "-" if self.max_abs is None else f"{self.max_abs:.3g}"
        shift = "-" if self.mean_shift is None else f"{self.mean_shift:+.3g}"
        lines += [
            "",
            f"Scores: {self.rows_moved:,} rows moved, max |served - validated| = {max_abs}, "
            f"mean |served - validated| = {mae}, mean shift = {shift}.",
            "",
            "| check | result |",
            "|---|---|",
            *(f"| {c} | {'pass' if self.checks[c] else 'FAIL'} |" for c in CHECKS),
        ]
        if self.first_error:
            lines += ["", f"First error: `{self.first_error[:300]}`"]
        return "\n".join(lines) + "\n"


def _cost(p: OperatingPoint) -> str:
    if p.cost_reference is None or p.cost_served is None:
        return "-"
    return f"{p.cost_reference:,.6g} → {p.cost_served:,.6g} (r = {p.cost_ratio:g})"


def positive_scores(outputs: NDArray[Any], positive_index: int = 1) -> NDArray[np.float64]:
    """One value per row: P(positive) from a probability matrix, else the only output."""
    v = np.asarray(outputs, dtype=np.float64)
    if v.ndim == 1:
        return v
    if v.shape[1] > 1:
        return v[:, positive_index]
    return v[:, 0]


def _same(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.bool_]:
    return (a == b) | (np.isnan(a) & np.isnan(b))


def evaluate(
    reference: NDArray[np.floating[Any]],
    outputs: NDArray[np.floating[Any]],
    ok: NDArray[np.bool_],
    thresholds: dict[str, float],
    *,
    status: NDArray[np.integer[Any]] | None = None,
    positive_index: int = 1,
    expected_outputs: int | None = None,
    labels: NDArray[np.integer[Any]] | None = None,
    cost_ratio: float | None = None,
    tolerance: Tolerance = Tolerance(),
    first_error: str | None = None,
) -> Report:
    """Judge served outputs (one row per golden row, NaN where refused) against the validated
    scores. ``ok`` marks the rows the server answered; the first row stands for a smoke test's
    single request."""
    ref = np.asarray(reference, dtype=np.float64)
    out = np.asarray(outputs, dtype=np.float64)
    if out.ndim == 1:
        out = out.reshape(-1, 1)
    answered = np.asarray(ok, dtype=bool)
    n = len(ref)
    if len(out) != n or len(answered) != n:
        raise ValueError(f"{n} reference rows but {len(out)} outputs and {len(answered)} flags")
    served = np.where(answered, positive_scores(out, positive_index), np.nan)

    diff = np.abs(served[answered] - ref[answered])
    max_abs = float(diff.max()) if diff.size else None
    mae = float(diff.mean()) if diff.size else None
    shift = served[answered] - ref[answered]
    mean_shift = float(shift.mean()) if shift.size else None
    moved = int((~_same(served[answered], ref[answered])).sum())

    y = None if labels is None else np.asarray(labels).astype(bool)
    points: dict[str, OperatingPoint] = {}
    changed = ~answered
    for name, t in thresholds.items():
        d_ref = decide(ref, t)
        d_srv = decide(np.nan_to_num(served, nan=-np.inf), t) & answered  # refused: no alert
        added = int((d_srv & ~d_ref).sum())
        removed = int((d_ref & ~d_srv).sum())
        flips = int((d_srv != d_ref).sum() + (~answered & ~d_ref).sum())
        changed |= d_srv != d_ref
        a_ref = int(d_ref.sum())
        point = OperatingPoint(
            threshold=float(t),
            flips=flips,
            alerts_reference=a_ref,
            alerts_served=int(d_srv.sum()),
            alerts_added=added,
            alerts_removed=removed,
            alert_churn=(added + removed) / a_ref if a_ref else None,
        )
        if y is not None:
            r = float(cost_ratio if cost_ratio is not None else 1.0)
            point.cost_ratio = r
            point.fp_reference = int((d_ref & ~y).sum())
            point.fn_reference = int((~d_ref & y).sum())
            point.fp_served = int((d_srv & ~y).sum())
            point.fn_served = int((~d_srv & y).sum())
            point.cost_reference = point.fp_reference + r * point.fn_reference
            point.cost_served = point.fp_served + r * point.fn_served
        points[name] = point

    rows_failed = int((~answered).sum())
    first = bool(answered[0]) if n else False
    first_values = out[0] if n else np.array([])
    schema = (
        first
        and (expected_outputs is None or out.shape[1] == expected_outputs)
        and bool(np.isfinite(first_values).all())
    )
    checks = {
        "smoke": first,
        "schema": schema,
        "mae": mae is not None and rows_failed == 0 and mae <= tolerance.mae,
        "decisions": rows_failed <= tolerance.max_failed_rows
        and all(p.flips <= tolerance.max_flips for p in points.values()),
    }
    statuses = Counter(int(s) for s in status) if status is not None else Counter()
    return Report(
        rows=n,
        rows_answered=int(answered.sum()),
        rows_failed=rows_failed,
        statuses={str(k): v for k, v in sorted(statuses.items())},
        outputs_per_row=int(out.shape[1]),
        expected_outputs=expected_outputs,
        rows_moved=moved,
        max_abs=max_abs,
        mae=mae,
        mean_shift=mean_shift,
        operating_points=points,
        checks=checks,
        passed=checks["decisions"],
        first_error=first_error,
        rows_changed=int(changed.sum()),
    )


# ---------------------------------------------------------------------------- bundles


@dataclass
class Bundle:
    """Everything a gate needs from validation time."""

    row_ids: NDArray[Any]
    X: NDArray[np.float64]
    reference: NDArray[np.float64]
    thresholds: dict[str, float]
    feature_names: list[str]
    labels: NDArray[Any] | None = None
    positive_index: int = 1
    expected_outputs: int | None = None
    cost_ratio: float | None = None
    # How a client sends the golden set: a wire format (v1, v2-fp64, v2-fp32) and how a
    # missing value is written (null; nan is not JSON).
    request: dict[str, Any] = field(default_factory=lambda: {"wire": "v2-fp64", "missing": "null"})
    meta: dict[str, Any] = field(default_factory=dict)


def write_bundle(bundle: Bundle, directory: str | Path) -> Path:
    directory = Path(directory)  # a pipeline's artifact path is a string
    directory.mkdir(parents=True, exist_ok=True)
    golden = pd.DataFrame(bundle.X, columns=pd.Index(bundle.feature_names))
    golden.insert(0, "row_id", bundle.row_ids)
    if bundle.labels is not None:
        golden.insert(1, "label", bundle.labels)
    golden.to_parquet(directory / "golden.parquet", index=False)
    pd.DataFrame({"row_id": bundle.row_ids, "score": bundle.reference}).to_parquet(
        directory / "reference.parquet", index=False
    )
    spec = {
        "version": BUNDLE_VERSION,
        "thresholds": bundle.thresholds,
        "feature_names": bundle.feature_names,
        "positive_index": bundle.positive_index,
        "expected_outputs": bundle.expected_outputs,
        "cost_ratio": bundle.cost_ratio,
        "request": bundle.request,
        "meta": bundle.meta,
    }
    (directory / "fidelity.json").write_text(json.dumps(spec, indent=2) + "\n")
    return directory


def load_bundle(directory: str | Path) -> Bundle:
    directory = Path(directory)
    spec = json.loads((directory / "fidelity.json").read_text())
    if spec.get("version") != BUNDLE_VERSION:
        found = spec.get("version")
        raise ValueError(f"bundle version {found!r}; this parity reads {BUNDLE_VERSION}")
    golden = pd.read_parquet(directory / "golden.parquet")
    ref = pd.read_parquet(directory / "reference.parquet").set_index("row_id")
    names = list(spec["feature_names"])
    return Bundle(
        row_ids=golden["row_id"].to_numpy(),
        X=golden[names].to_numpy(dtype=np.float64),
        reference=ref.loc[golden["row_id"], "score"].to_numpy(dtype=np.float64),
        thresholds={k: float(v) for k, v in spec["thresholds"].items()},
        feature_names=names,
        labels=golden["label"].to_numpy() if "label" in golden.columns else None,
        positive_index=int(spec.get("positive_index", 1)),
        expected_outputs=spec.get("expected_outputs"),
        cost_ratio=spec.get("cost_ratio"),
        request=dict(spec.get("request") or {}),
        meta=dict(spec.get("meta") or {}),
    )


def log_bundle(bundle: Bundle, artifact_path: str = "fidelity") -> None:
    """Log a bundle to the active MLflow run, next to the model it validates."""
    import tempfile

    import mlflow

    with tempfile.TemporaryDirectory() as tmp:
        mlflow.log_artifacts(str(write_bundle(bundle, Path(tmp))), artifact_path)


def bundle_from_table(
    golden: pd.DataFrame,
    scores: Any,
    thresholds: dict[str, float],
    *,
    features: list[str] | None = None,
    label: str | None = None,
    row_id: str | None = None,
    positive_index: int = 1,
    expected_outputs: int | None = None,
    cost_ratio: float | None = None,
    wire: str = "v2-fp64",
    meta: dict[str, Any] | None = None,
) -> Bundle:
    """A bundle from a team's own golden rows and the scores its validated model gave them.

    ``golden`` holds the features (every column but ``label`` and ``row_id`` unless
    ``features`` names them, in the model's order), and ``scores`` one validated score per row:
    P(positive), or whatever the deployment will return for the positive class. The features
    must be numeric, as KServe's tabular servers take them; a missing value is NaN.
    """
    reserved = {c for c in (label, row_id) if c}
    names = list(features) if features else [str(c) for c in golden.columns if c not in reserved]
    absent = [c for c in [*names, *reserved] if c not in golden.columns]
    if absent:
        raise ValueError(f"not in the golden table: {', '.join(absent)}")
    text = [c for c in names if not pd.api.types.is_numeric_dtype(golden[c])]
    if text:
        raise ValueError(
            "the gate sends a numeric tensor, as KServe's tabular servers take it; encode these "
            f"columns the way the model's input expects first: {', '.join(text)}"
        )
    reference = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(reference) != len(golden):
        raise ValueError(f"{len(golden)} golden rows but {len(reference)} scores")
    if not thresholds:
        raise ValueError("at least one threshold is needed: the decisions are score >= t")
    labels = None
    if label:
        values = golden[label]
        if not (pd.api.types.is_bool_dtype(values) or set(values.unique()) <= {0, 1}):
            raise ValueError(f"labels in {label!r} must be 0/1 or true/false (1 = positive)")
        labels = values.to_numpy().astype(int)
    if cost_ratio is not None and labels is None:
        raise ValueError("a cost ratio needs labels")
    ids = golden[row_id].to_numpy() if row_id else np.arange(len(golden))
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("row ids must be unique")
    return Bundle(
        row_ids=ids,
        X=golden[names].to_numpy(dtype=np.float64),
        reference=reference,
        thresholds={str(k): float(v) for k, v in thresholds.items()},
        feature_names=names,
        labels=labels,
        positive_index=positive_index,
        expected_outputs=expected_outputs,
        cost_ratio=cost_ratio,
        request={"wire": wire, "missing": "null"},
        meta=dict(meta or {}),
    )


# ---------------------------------------------------------------------------- a live endpoint


def check(
    bundle: Bundle,
    base_url: str,
    model_name: str,
    *,
    wire: str | None = None,
    batch_size: int = 32,
    headers: dict[str, str] | None = None,
    outputs: tuple[str, ...] | None = None,
    tolerance: Tolerance = Tolerance(),
    timeout: float = 120,
) -> Report:
    """Replay the bundle's golden set through an endpoint and judge the answers.

    ``outputs`` names the V2 outputs to ask for, for a server that chooses them per request:
    MLServer's scikit-learn runtime returns ``predict`` unless asked for ``predict_proba``.
    """
    import requests

    from parity.serving.protocol import RequestConfig
    from parity.serving.replay import Endpoint, replay

    request = {**bundle.request, "batch_size": batch_size}
    if wire is not None:
        request["wire"] = wire
    if outputs is not None:
        request["outputs"] = list(outputs)
    config = RequestConfig.parse(
        request.get("wire", "v2-fp64"),
        missing=request.get("missing", "null"),
        batch_size=int(request["batch_size"]),
    )
    endpoint = Endpoint(base_url, model_name, headers=tuple((headers or {}).items()))
    with requests.Session() as session:
        asked = tuple(request.get("outputs") or ())
        result = replay(session, endpoint, bundle.X, config, timeout, request_outputs=asked)
    summary = result.summary()
    first_error = next(iter(summary["first_error"].values()), None)
    report = evaluate(
        bundle.reference,
        result.outputs,
        result.ok,
        bundle.thresholds,
        status=result.status,
        positive_index=bundle.positive_index,
        expected_outputs=bundle.expected_outputs,
        labels=bundle.labels,
        cost_ratio=bundle.cost_ratio,
        tolerance=tolerance,
        first_error=first_error,
    )
    report.meta = {
        "endpoint": endpoint.url(config),
        "request": request,
        "latency_ms": summary["latency_ms"],
        "bundle": bundle.meta,
    }
    return report
