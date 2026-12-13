"""Gate bundles and gate reports for the corpus: what RQ3 and RQ4 run the gate on.

``bundle_for`` builds the bundle a team's validation step would have logged for one of the
corpus models (its golden set, the reference scores, the frozen thresholds). ``served_report``
judges a recorded serving run with the same ``gate.evaluate`` a live gate uses.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from parity import gate
from parity.serving.staging import golden_matrix, load_staged
from parity.workspace import ModelRecord, Workspace

__all__ = ["bundle_for", "expected_outputs", "served_report"]


def expected_outputs(record: ModelRecord) -> int:
    """What a faithful KServe answer holds per row: a scikit-learn model's probability matrix
    (two columns), or XGBoost's and LightGBM's one score."""
    return 2 if record.flavor == "sklearn" else 1


def bundle_for(ws: Workspace, record: ModelRecord) -> gate.Bundle:
    if record.task != "tabular":
        raise ValueError(f"{record.key}: the gate judges tabular models")
    row_ids, X = golden_matrix(record, ws)
    ref = pd.read_parquet(ws.reference_dir(record.dataset) / f"{record.model}.parquet")
    ref = ref.set_index("row_id").loc[row_ids]
    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    thresholds = record.thresholds
    if thresholds is None:
        raise ValueError(f"{record.key}: no thresholds recorded (a text model?)")
    return gate.Bundle(
        row_ids=row_ids,
        X=X,
        reference=ref["score"].to_numpy(dtype=np.float64),
        thresholds=thresholds.as_dict(),
        feature_names=list(schema["feature_names"]),
        labels=ref["label"].to_numpy(),
        positive_index=load_staged(record, ws).positive_index,
        expected_outputs=expected_outputs(record),
        cost_ratio=float(thresholds.cost_ratio),
        meta={"dataset": record.dataset, "model": record.model, "model_uri": record.model_uri},
    )


def served_report(
    bundle: gate.Bundle,
    sidecar: dict[str, Any],
    frame: pd.DataFrame,
    tolerance: gate.Tolerance | None = None,
    thresholds: dict[str, float] | None = None,
) -> gate.Report:
    """The gate's report on a recorded serving run (the golden rows it covered, in its order)."""
    reference = pd.Series(bundle.reference, index=bundle.row_ids).loc[frame["row_id"]]
    labels = (
        None
        if bundle.labels is None
        else pd.Series(bundle.labels, index=bundle.row_ids).loc[frame["row_id"]].to_numpy()
    )
    outputs = frame[sorted((c for c in frame.columns if c.startswith("out_")), key=_index)]
    # What the deployment was asked for: probabilities have one column per class.
    expected = 2 if sidecar.get("output_kind") == "proba" else bundle.expected_outputs
    errors = (sidecar.get("replay") or {}).get("first_error") or {}
    first_error = next(iter(errors.values()), None)
    report = gate.evaluate(
        reference.to_numpy(dtype=np.float64),
        outputs.to_numpy(dtype=np.float64),
        frame["ok"].to_numpy(dtype=bool),
        thresholds or bundle.thresholds,
        status=frame["status"].to_numpy(),
        positive_index=bundle.positive_index,
        expected_outputs=expected,
        labels=labels,
        cost_ratio=bundle.cost_ratio,
        tolerance=tolerance or gate.Tolerance(),
        first_error=first_error,
    )
    report.meta = {"path": sidecar["path"], **bundle.meta}
    return report


def _index(column: str) -> int:
    return int(column.removeprefix("out_"))
