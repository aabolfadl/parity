"""RQ3: what each divergence costs at the operating points a team runs.

RQ1 counted the decisions a serving path flips and RQ2 explained why. RQ3 prices them. Every
recorded tabular run is judged by the gate itself (``bundles.served_report``), so the numbers here
are the ones a gate in front of that deployment would have printed:

  alerts   added, removed, and the churn of the alert list, (added + removed) / validated alerts:
           the measure KONTOGRAPH reported for an ONNX export (12% of alerts changed by a mean
           absolute score difference of 7.4e-8)
  cost     FP + r*FN on the golden labels, validated vs served, at the dataset's ratio r (5)
  ratio    the cost-optimal threshold depends on r, and r is an assumption for five of the six
           datasets (credit-g's comes from its documentation). The threshold is chosen again on
           the calibration split for each r in COST_RATIOS and every run judged at it, so the
           result does not hang on one assumed number

A refused row raises no alert, the way a client that fails open behaves. A deployment that never
answered has no decisions to price; it is listed with its error and no operating points.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from parity import bundles, datasets, gate, models, thresholds
from parity.compare import _base, served_runs
from parity.config import Corpus, TabularDataset
from parity.reference import _load_reference
from parity.tables import _md
from parity.workspace import ModelRecord, Workspace

COST_RATIOS = (1.0, 2.0, 5.0, 10.0, 20.0)

POINT_COLUMNS = [
    "point",
    "frozen",
    "cost_ratio",
    "threshold",
    "flips",
    "alerts_reference",
    "alerts_served",
    "alerts_added",
    "alerts_removed",
    "alert_churn",
    "fp_reference",
    "fp_served",
    "fn_reference",
    "fn_served",
    "cost_reference",
    "cost_served",
]


class CalibrationError(RuntimeError):
    """The calibration split rebuilt today does not give the thresholds the corpus froze."""


def calibration(
    ws: Workspace, corpus: Corpus, spec: TabularDataset, record: ModelRecord
) -> tuple[NDArray[np.float64], NDArray[np.int8]]:
    """The reference model's scores and the labels on the calibration split (cached).

    Rebuilt from the pinned dataset and split, then checked: the frozen cost and budget
    thresholds must come out of them exactly, or the sweep would judge against other numbers.
    """
    cache = ws.reference_dir(spec.name) / f"{record.model}.calibration.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        if (frame["model_id"] == record.model_id).all():
            return frame["score"].to_numpy(np.float64), frame["label"].to_numpy(np.int8)
    raw, source = datasets.fetch(spec, ws.cache / "openml")
    ds = datasets.encode(raw, spec, source)
    sp = datasets.split(ds, corpus.splits, corpus.seed, corpus.golden_rows_for(spec))
    X, y = ds.X[sp.calibration], ds.y[sp.calibration]
    scores = np.asarray(models.positive_scores(_load_reference(record), X), dtype=np.float64)
    _check(record, scores, y)
    pd.DataFrame(
        {"row_id": sp.calibration, "label": y, "score": scores, "model_id": record.model_id}
    ).to_parquet(cache, index=False)
    return scores, y


def _check(record: ModelRecord, scores: NDArray[np.float64], y: NDArray[np.int8]) -> None:
    frozen = record.thresholds
    if frozen is None:
        raise CalibrationError(f"{record.key}: no thresholds recorded")
    again = thresholds.choose(scores, y, frozen.cost_ratio, frozen.alert_rate)
    if (again.cost, again.budget) != (frozen.cost, frozen.budget):
        raise CalibrationError(
            f"{record.key}: the calibration split gives cost {again.cost!r} and budget "
            f"{again.budget!r}, the corpus froze {frozen.cost!r} and {frozen.budget!r}"
        )


def cost_thresholds(
    scores: NDArray[np.float64], y: NDArray[np.int8], ratios: Iterable[float]
) -> dict[float, float]:
    return {float(r): thresholds.cost_optimal(scores, y, r) for r in ratios}


def _points(report: gate.Report, frozen: bool, rename: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for name, p in report.operating_points.items():
        row = {"point": rename.get(name, name), "frozen": frozen, **dataclasses.asdict(p)}
        rows.append({k: row[k] for k in POINT_COLUMNS})
    return rows


def judge(
    bundle: gate.Bundle,
    sweep: dict[float, float],
    sidecar: dict[str, Any],
    frame: pd.DataFrame,
) -> tuple[gate.Report, list[dict[str, Any]]]:
    """The gate's report at the frozen operating points, and one row per operating point,
    the cost-ratio sweep included (the frozen ratio's threshold is the frozen cost point)."""
    report = bundles.served_report(bundle, sidecar, frame)
    rows = _points(report, True, {})
    for r, t in sweep.items():
        if r == bundle.cost_ratio:
            continue
        swept = dataclasses.replace(bundle, thresholds={"cost": t}, cost_ratio=r)
        rows += _points(bundles.served_report(swept, sidecar, frame), False, {})
    return report, rows


def _run_columns(report: gate.Report) -> dict[str, Any]:
    return {
        "rows": report.rows,
        "rows_failed": report.rows_failed,
        "rows_moved": report.rows_moved,
        "max_abs": report.max_abs,
        "mae": report.mae,
        "mean_shift": report.mean_shift,
        "schema_ok": report.checks["schema"],
        "gate_passed": report.passed,
    }


def run(
    ws: Workspace,
    corpus: Corpus,
    *,
    ratios: Iterable[float] = COST_RATIOS,
    triage: pd.DataFrame | None = None,
    progress: Any = None,
) -> pd.DataFrame:
    """One row per (tabular served run, operating point); a run that never answered gets one
    row with its error and no point."""
    records = ws.read_index()
    specs = {s.name: s for s in corpus.datasets}
    ratios = tuple(ratios)
    cache: dict[str, tuple[gate.Bundle, dict[float, float]]] = {}
    out: list[dict[str, Any]] = []
    for sidecar, parquet in served_runs(ws):
        rec = sidecar["record"]
        if rec.get("task", "tabular") != "tabular" or rec["dataset"] not in specs:
            continue
        key = f"{rec['dataset']}/{rec['model']}"
        if key not in cache:
            record = records[key]
            scores, y = calibration(ws, corpus, specs[rec["dataset"]], record)
            cache[key] = (bundles.bundle_for(ws, record), cost_thresholds(scores, y, ratios))
            if progress is not None:
                progress(key)
        bundle, sweep = cache[key]
        base = _base(sidecar)
        del base["image_digest"]  # in comparison.csv, keyed the same way
        if parquet is None:
            stage = (sidecar.get("error") or {}).get("stage", "replay")
            out.append({**base, "rows": 0, "error": f"never answered ({stage})"})
            continue
        report, points = judge(bundle, sweep, sidecar, pd.read_parquet(parquet))
        run_cols = {**base, **_run_columns(report), "error": report.first_error}
        out += [{**run_cols, **p} for p in points]
    frame = pd.DataFrame(out)
    if triage is not None and not frame.empty:
        causes = triage[["path", "dataset", "model", "cause", "case", "control"]]
        frame = frame.merge(causes, on=["path", "dataset", "model"], how="left")
    return frame


# ---------------------------------------------------------------------------- faults

# What went wrong, in the words a team deploying the model would use. A run gets the first class
# that applies, so a run with two faults (labels sent over FP32, say) is counted once, under the
# one that dominates what it serves.
FAULTS: dict[str, str] = {
    "unloadable": "the runtime can't load the model",
    "refused": "the server or the model refuses the request",
    "labels": "labels instead of scores (the server's default predict)",
    "mlserver": "MLServer 1.5.0 (scikit-learn 1.4.1) serves the model",
    "v1-null": "a missing value sent as V1 null into an imputer",
    "fp32": "features sent as an FP32 tensor",
    "batch-1": "one row per request",
    "none": "no fault: scores identical, or within a forest's own thread jitter",
}


def _text(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


def fault(row: dict[str, Any]) -> str:
    case, factor = _text(row.get("case")), _text(row.get("config_factor"))
    if row["rows"] == 0 or "can't be loaded" in case:
        return "unloadable"
    if "refuses" in case:
        return "refused"
    if "predict-default" in factor:
        return "labels"
    if "mlserver image" in case:
        return "mlserver"
    if "V1 null" in case:
        return "v1-null"
    if "fp32" in factor:
        return "fp32"
    if case.startswith("batch"):
        return "batch-1"
    return "none"


# ---------------------------------------------------------------------------- tables

KONTOGRAPH = {"mae": 7.4e-8, "decisions": 0.0026, "alerts": 0.12}
RUN_KEY = ["path", "dataset", "model"]


def _with_derived(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["fault"] = [fault(r) for r in f.to_dict("records")]
    f["changed"] = f["flips"] - f["rows_failed"]  # decisions changed on rows that were answered
    f["delta_cost"] = (f["cost_served"] - f["cost_reference"]) / f["cost_reference"]
    return f


def _where(frame: pd.DataFrame, mask: Any) -> pd.DataFrame:
    return pd.DataFrame(frame.loc[mask])


def _runs(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(frame.drop_duplicates(subset=RUN_KEY))


def _values(frame: pd.DataFrame, column: str) -> NDArray[np.float64]:
    v = frame[column].to_numpy(dtype=np.float64)
    return v[~np.isnan(v)]


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}%" if x else "0"


def _share(x: float) -> str:
    return f"{100 * x:.1f}%"


def _median_max(v: NDArray[np.float64], fmt: Any) -> str:
    if v.size == 0:
        return "-"
    if (v == 0).all():
        return "0"
    return f"{fmt(float(np.median(v)))} (max {fmt(float(v.max()))})"


def by_fault(frame: pd.DataFrame) -> pd.DataFrame:
    """Each fault at the frozen operating points: what changed, summed over its runs."""
    f = _with_derived(frame)
    out = []
    for name, label in FAULTS.items():
        runs = _runs(_where(f, f["fault"] == name))
        if runs.empty:
            continue
        never = int((runs["rows"] == 0).sum())
        frozen = _where(f, (f["fault"] == name) & (f["rows"] > 0) & (f["frozen"] == True))  # noqa: E712
        for point in ("fixed", "cost", "budget"):
            p = _where(frozen, frozen["point"] == point)
            first = point == "fixed"
            out.append(
                {
                    "fault": label if first else "",
                    "runs": (f"{len(runs)}" + (f" ({never} never answered)" if never else ""))
                    if first
                    else "",
                    "operating point": point,
                    "rows refused": f"{int(p['rows_failed'].sum()):,}",
                    "decisions changed": f"{int(p['changed'].sum()):,}",
                    "alerts validated → served": (
                        f"{int(p['alerts_reference'].sum()):,} → {int(p['alerts_served'].sum()):,}"
                    ),
                    "alert churn, median (max)": _median_max(_values(p, "alert_churn"), _share),
                    "cost Δ, median (max)": _median_max(_values(p, "delta_cost"), _pct),
                }
            )
    return pd.DataFrame(out)


def ratio_sweep(frame: pd.DataFrame) -> pd.DataFrame:
    """Decisions changed at the cost-optimal threshold for each cost ratio, with the median
    change in cost, for the faults that change any decision on answered rows."""
    f = _with_derived(frame)
    f = _where(f, (f["rows"] > 0) & (f["point"] == "cost"))
    out = []
    for name, label in FAULTS.items():
        g = _where(f, f["fault"] == name)
        if g.empty or int(g["changed"].sum()) == 0:
            continue
        row: dict[str, str] = {"fault": label}
        for r in sorted(set(g["cost_ratio"].tolist())):
            at = _where(g, g["cost_ratio"] == r)
            cost = _values(at, "delta_cost")
            median = _pct(float(np.median(cost))) if cost.size else "-"
            row[f"r = {r:g}"] = f"{int(at['changed'].sum()):,} ({median})"
        out.append(row)
    return pd.DataFrame(out)


def kontograph(frame: pd.DataFrame, dataset: str = "creditcard-fraud") -> pd.DataFrame:
    """The KONTOGRAPH measurement on public data: mean absolute score difference (the statistic
    KONTOGRAPH reported), mean score shift, share of decisions changed and share of alerts
    changed, at the alert budget, for each fault that changes a fraud alert."""
    f = _with_derived(frame)
    f = _where(
        f,
        (f["dataset"] == dataset)
        & (f["rows"] > 0)
        & (f["frozen"] == True)  # noqa: E712
        & (f["point"] == "budget")
        & (f["changed"] > 0)
        & (f["rows_failed"] == 0),
    )
    out: list[dict[str, str]] = [
        {
            "deployment": "KONTOGRAPH: ONNX export of an AML model (their data)",
            "runs": "",
            "mean abs. score difference": f"{KONTOGRAPH['mae']:.1e}",
            "mean score shift": "",
            "decisions changed": f"{KONTOGRAPH['decisions']:.3%}",
            "alerts changed": _share(KONTOGRAPH["alerts"]),
        }
    ]
    for name in FAULTS:
        for model in dict.fromkeys(f["model"].tolist()):
            g = _where(f, (f["fault"] == name) & (f["model"] == model))
            if g.empty:
                continue
            rows = float(g["rows"].iloc[0])
            out.append(
                {
                    "deployment": f"{model}: {FAULTS[name]}",
                    "runs": str(len(g)),
                    "mean abs. score difference": f"{float(np.median(_values(g, 'mae'))):.1e}",
                    "mean score shift": f"{float(np.median(_values(g, 'mean_shift'))):+.1e}",
                    "decisions changed": f"{float(np.median(_values(g, 'changed'))) / rows:.3%}",
                    "alerts changed": _share(float(np.median(_values(g, "alert_churn")))),
                }
            )
    return pd.DataFrame(out)


def markdown(frame: pd.DataFrame) -> str:
    runs = _runs(frame)
    sections = [
        "# Consequence (RQ3): tables",
        "Generated by `parity consequence` from `consequence.csv` next to this file. Every "
        "recorded tabular run is judged by the gate itself (`parity.bundles.served_report`) at "
        "the operating points frozen on the calibration split. Interpretation: the README and "
        "[docs/design.md](../../docs/design.md) §7.",
        f"{len(runs):,} served runs over {runs['dataset'].nunique()} datasets and "
        f"{runs['model'].nunique()} model families. *Decisions changed* counts answered rows "
        "whose decision differs from the validated one; a refused row is counted under *rows "
        "refused* and raises no alert (a client that fails open). *Alert churn* is (alerts added "
        "+ alerts lost) / validated alerts, per run. *Cost* is FP + 5·FN on the golden labels; "
        "Δ is served over validated, per run.",
        "## 1. What each fault changes at the frozen operating points",
        _md(by_fault(frame)),
        "## 2. The cost ratio decides how much a fault costs",
        "The cost-optimal threshold chosen again on the calibration split for each ratio r (the "
        "corpus froze r = 5). Each cell: decisions changed over the fault's runs, and the median "
        "change in cost.",
        _md(ratio_sweep(frame)),
        "## 3. The KONTOGRAPH comparison: creditcard-fraud at the alert budget",
        "Runs that answered every row and changed at least one alert. Medians over runs.",
        _md(kontograph(frame)),
    ]
    return "\n\n".join(sections) + "\n"


def write(frame: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "consequence.csv", index=False)
    path = out_dir / "tables.md"
    path.write_text(markdown(frame))
    return path
