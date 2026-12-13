"""Validated scores from an MLflow model, for ``parity gate bundle --model``.

Run it where the model was validated: it needs MLflow and the model's own libraries
(scikit-learn, XGBoost or LightGBM), which the gate itself does not.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FLAVORS = ("sklearn", "xgboost", "lightgbm")


def load(model_uri: str) -> Any:
    """The model behind an MLflow URI (``models:/name/1``, ``runs:/<id>/model``, a local
    directory), loaded with its native flavor so its probabilities are reachable."""
    try:
        import mlflow
        from mlflow.models import get_model_info
    except ImportError as e:  # the gate's core install has no MLflow
        raise RuntimeError(
            "--model loads the model with MLflow: install parity where the model was validated, "
            "next to its libraries (pip install 'serving-parity[mlflow]'), or pass --scores"
        ) from e
    flavors = get_model_info(model_uri).flavors
    for flavor in FLAVORS:
        if flavor in flavors:
            return getattr(mlflow, flavor).load_model(model_uri)
    found = ", ".join(sorted(flavors)) or "none"
    raise ValueError(
        f"{model_uri}: no scikit-learn, XGBoost or LightGBM flavor (found: {found}); "
        "score the golden rows yourself and pass --scores"
    )


def predict(model: Any, X: pd.DataFrame) -> NDArray[np.float64]:
    """What a faithful deployment returns: ``predict_proba`` when the model has it, else a
    native booster's probabilities."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X), dtype=np.float64)
    if type(model).__module__.startswith("xgboost"):
        import xgboost

        return np.asarray(model.predict(xgboost.DMatrix(X)), dtype=np.float64)
    return np.asarray(model.predict(X), dtype=np.float64)
