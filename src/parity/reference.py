"""The reference path: the "validated" world.

Each logged artifact is reloaded from MLflow in-process, in the training environment, and the
golden set is scored in one call, the way a notebook or a pipeline step validates a model.
For every row it records:

  score          P(positive) from the native flavor's predict_proba, upcast to float64
                 (``score_dtype`` in the sidecar keeps the native dtype: XGBoost's is float32)
  predict        the native ``predict`` label (a hard label at the model's internal 0.5)
  pyfunc         what ``mlflow.pyfunc`` returns, which is what an MLflow-based server returns
  decision_*     score >= threshold, for each frozen operating point

It also reloads the artifact ``repeat`` times and compares scores bit for bit: if the reference
does not agree with itself, no serving path can be expected to.

Random forests are scored single-threaded. scikit-learn's forest ``predict_proba`` adds the
per-tree probabilities from several threads in whatever order the threads finish, and float
addition is not associative. With the pickled ``n_jobs=8``, 1 to 4 rows in 5,000 moved by 1-2
ULP between identical calls on four of the six datasets. With ``n_jobs=1`` the sum runs in
tree order and is bit-for-bit repeatable, so that is the reference. The as-logged
(multi-threaded) jitter is measured and stored as ``threading_noise``. sklearnserver runs the
forest with the pickled ``n_jobs``, so served scores carry the same jitter, and the comparator
must not count it as a divergence.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow.lightgbm as mlflow_lightgbm
import mlflow.pyfunc as mlflow_pyfunc
import mlflow.sklearn as mlflow_sklearn
import mlflow.xgboost as mlflow_xgboost
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score, roc_auc_score

from parity import datasets, models, provenance, thresholds
from parity.workspace import ModelRecord, Workspace

Log = Callable[[str], None]

# Parameters set after loading so that the reference is deterministic (see module docstring).
REFERENCE_OVERRIDES: dict[str, dict[str, Any]] = {"rf": {"n_jobs": 1}}


def load_native(record: ModelRecord) -> Any:
    if record.flavor == "sklearn":
        return mlflow_sklearn.load_model(record.model_uri)
    if record.flavor == "xgboost":
        return mlflow_xgboost.load_model(record.model_uri)
    if record.flavor == "lightgbm":
        return mlflow_lightgbm.load_model(record.model_uri)
    raise ValueError(f"no native loader for flavor {record.flavor!r}")


def bitwise_differences(a: NDArray[Any], b: NDArray[Any]) -> int:
    """Rows whose values differ in any bit (NaN equals NaN with the same payload)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        raise ValueError("arrays must share dtype and shape")
    uint = {2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize]
    av = np.ascontiguousarray(a).view(uint).reshape(a.shape[0], -1)
    bv = np.ascontiguousarray(b).view(uint).reshape(b.shape[0], -1)
    return int((av != bv).any(axis=1).sum())


def ulp_distance(a: NDArray[np.floating[Any]], b: NDArray[np.floating[Any]]) -> NDArray[np.int64]:
    """Distance in units in the last place: how many representable floats lie between a and b.

    Both arrays must share a float dtype. Uses the standard trick of mapping each float's bit
    pattern to an integer that increases monotonically with the float's value.
    """
    if a.dtype != b.dtype or a.dtype.kind != "f":
        raise ValueError("arrays must share a float dtype")
    itype = {4: np.int32, 8: np.int64}[a.dtype.itemsize]
    lowest = np.iinfo(itype).min

    def ordered(x: NDArray[Any]) -> NDArray[np.int64]:
        i = np.ascontiguousarray(x).view(itype).astype(np.int64)
        return np.where(i < 0, lowest - i, i)

    return np.abs(ordered(a) - ordered(b))


def _scores(model: Any, X: NDArray[np.float64]) -> NDArray[Any]:
    return np.asarray(models.positive_scores(model, X))


def _load_reference(record: ModelRecord) -> Any:
    model = load_native(record)
    overrides = REFERENCE_OVERRIDES.get(record.model)
    if overrides:
        model.set_params(**overrides)
    return model


def threading_noise(
    record: ModelRecord, X: NDArray[np.float64], reference: NDArray[Any], runs: int
) -> dict[str, Any] | None:
    """How far the as-logged (multi-threaded) model strays from the deterministic reference."""
    overrides = REFERENCE_OVERRIDES.get(record.model)
    if not overrides or record.thresholds is None:
        return None
    model = load_native(record)
    as_logged = {k: model.get_params()[k] for k in overrides}
    rows: set[int] = set()
    max_ulp = 0
    flips = dict.fromkeys(record.thresholds.as_dict(), 0)
    for _ in range(runs):
        s = _scores(model, X)
        differ = np.flatnonzero(s != reference)
        rows.update(int(i) for i in differ)
        if differ.size:
            max_ulp = max(max_ulp, int(ulp_distance(s, reference).max()))
        for policy, t in record.thresholds.as_dict().items():
            flipped = thresholds.decide(s, t) != thresholds.decide(reference, t)
            flips[policy] = max(flips[policy], int(flipped.sum()))
    return {
        "as_logged": as_logged,
        "runs": runs,
        "rows_differing": len(rows),
        "max_ulp": max_ulp,
        "max_decision_flips": flips,
    }


def _safe_metric(fn: Callable[..., Any], y: NDArray[Any], s: NDArray[Any]) -> float | None:
    return float(fn(y, s)) if len(np.unique(y)) == 2 else None


def run_tabular(record: ModelRecord, ws: Workspace, repeat: int) -> dict[str, Any]:
    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    golden = pd.read_parquet(record.golden_path)
    X = datasets.golden_matrix(golden, schema["feature_names"])
    y = golden["label"].to_numpy()
    if record.thresholds is None:
        raise ValueError(f"{record.key} has no thresholds")

    t0 = time.perf_counter()
    model = _load_reference(record)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    native = _scores(model, X)
    score_s = time.perf_counter() - t0
    predicted = np.asarray(model.predict(X)).astype(np.int64)

    pyfunc = mlflow_pyfunc.load_model(record.model_uri)
    pyfunc_out = np.asarray(pyfunc.predict(X)).reshape(len(X), -1)
    pyfunc_label = pyfunc_out[:, 0] if pyfunc_out.shape[1] == 1 else None

    rows_differing = 0
    for _ in range(repeat - 1):
        again = _scores(_load_reference(record), X)
        rows_differing = max(rows_differing, bitwise_differences(native, again))
    noise = threading_noise(record, X, native, runs=max(repeat, 5))

    score = native.astype(np.float64)
    out = pd.DataFrame(
        {"row_id": golden["row_id"], "label": y, "score": score, "predict": predicted}
    )
    if pyfunc_label is not None:
        out["pyfunc"] = pyfunc_label
    decisions: dict[str, NDArray[np.bool_]] = {}
    for policy, t in record.thresholds.as_dict().items():
        decisions[policy] = thresholds.decide(score, t)
        out[f"decision_{policy}"] = decisions[policy]

    flagged_by_predict = predicted == 1
    sidecar: dict[str, Any] = {
        "record": record.model_dump(mode="json"),
        "rows": len(out),
        "score_dtype": str(native.dtype),
        "timing_s": {"load": round(load_s, 4), "score": round(score_s, 4)},
        "self_consistency": {"repeats": repeat, "rows_differing": rows_differing},
        "reference_overrides": REFERENCE_OVERRIDES.get(record.model, {}),
        "threading_noise": noise,
        "pyfunc_matches_predict": (
            bool(np.array_equal(pyfunc_label.astype(np.int64), predicted))
            if pyfunc_label is not None
            else None
        ),
        "alert_rate": {p: float(d.mean()) for p, d in decisions.items()},
        # How often "the label the model returns" disagrees with "the decision we validated":
        # the method-semantics gap a server that returns predict() would open.
        "predict_vs_decision_disagreement": {
            p: float((flagged_by_predict != d).mean()) for p, d in decisions.items()
        },
        "golden_roc_auc": _safe_metric(roc_auc_score, y, score),
        "golden_average_precision": _safe_metric(average_precision_score, y, score),
        "environment": provenance.environment(),
    }
    out_dir = ws.reference_dir(record.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{record.model}.parquet", index=False)
    (out_dir / f"{record.model}.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar


def run(
    ws: Workspace,
    dataset_names: list[str] | None,
    model_names: list[str] | None,
    repeat: int,
    log: Log,
) -> list[dict[str, Any]]:
    ws.init()
    records = ws.read_index()
    if not records:
        raise RuntimeError("no models built yet: run `parity corpus build` first")
    selected = [
        r
        for r in records.values()
        if (not dataset_names or r.dataset in dataset_names)
        and (not model_names or r.model in model_names)
    ]
    results: list[dict[str, Any]] = []
    for record in sorted(selected, key=lambda r: (r.task, r.key)):
        if record.task == "tabular":
            sidecar = run_tabular(record, ws, repeat)
        else:
            from parity import text

            sidecar = text.run_reference(record, ws, repeat)
        results.append(sidecar)
        log(f"  {record.key}: {sidecar['rows']} rows recorded")
    write_summary(ws, results)
    return results


def summary_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for s in results:
        rec = s["record"]
        th = rec.get("thresholds") or {}
        rows.append(
            {
                "dataset": rec["dataset"],
                "model": rec["model"],
                "runtime": rec["runtime"],
                "golden_rows": s["rows"],
                "score_dtype": s.get("score_dtype"),
                "test_roc_auc": rec["metrics"].get("test_roc_auc"),
                "test_ap": rec["metrics"].get("test_average_precision"),
                "accuracy": s.get("accuracy"),
                "t_cost": th.get("cost"),
                "t_budget": th.get("budget"),
                "alerts_cost": (s.get("alert_rate") or {}).get("cost"),
                "alerts_budget": (s.get("alert_rate") or {}).get("budget"),
                "predict_vs_cost": (s.get("predict_vs_decision_disagreement") or {}).get("cost"),
                "self_consistent": s["self_consistency"]["rows_differing"] == 0,
                "thread_noise_rows": (s.get("threading_noise") or {}).get("rows_differing"),
                "thread_noise_max_ulp": (s.get("threading_noise") or {}).get("max_ulp"),
            }
        )
    return rows


def write_summary(ws: Workspace, results: list[dict[str, Any]]) -> Path:
    path = ws.root / "reference" / "summary.csv"
    new = pd.DataFrame(summary_rows(results))
    if path.exists():
        old = pd.read_csv(path)
        keys = set(zip(new["dataset"], new["model"], strict=True))
        keep = [(d, m) not in keys for d, m in zip(old["dataset"], old["model"], strict=True)]
        new = pd.DataFrame(pd.concat([old.loc[keep], new], ignore_index=True))
    order = sorted(range(len(new)), key=lambda i: (new["dataset"].iat[i], new["model"].iat[i]))
    new.iloc[order].to_csv(path, index=False)
    return path
