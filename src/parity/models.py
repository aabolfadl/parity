"""The five model families, with library defaults plus one stability fix.

Defaults are deliberate: TabArena and Grinsztajn et al. both report default configurations as
baselines, and parity studies serving fidelity, not accuracy. Hyper-parameter search would add
nothing to the question and a lot to the compute budget. Seeds and threading are set so that
training is reproducible.

The one deviation: LightGBM and HistGradientBoosting get XGBoost's default leaf regularisation
(a minimum leaf hessian of 1 and an L2 penalty of 1). With library defaults, both diverge on
the fraud dataset (0.17% positives). Confident negatives have hessians near zero, so Newton
leaf values -G/H explode: LightGBM's reached |4038| in log-odds, its test ROC-AUC fell from
0.90 after one tree to 0.58 after 100, and scores saturated at exactly 0 and 1. With the fix:
LightGBM 0.979, HGB 0.969, and the other datasets move by at most +0.003. Applied to every
dataset, so each family has one configuration.

How categorical codes reach each family:
  lr    one-hot encoded inside the pipeline (by column position), median/mode imputation
  rf    codes used as ordinal numbers; NaN handled natively (scikit-learn >= 1.4)
  hgb   native categorical support (``categorical_features``); NaN handled natively
  xgb   codes used as ordinal numbers; NaN handled natively. XGBoost's own categorical
        support needs pandas ``category`` columns, which KServe's xgbserver never receives
  lgbm  native categorical support (``categorical_feature``, stored in the model file)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from parity.config import ModelKind

Classifier = Any  # scikit-learn-compatible estimator with predict_proba and classes_

FLAVOR: dict[ModelKind, str] = {
    "lr": "sklearn",
    "rf": "sklearn",
    "hgb": "sklearn",
    "xgb": "xgboost",
    "lgbm": "lightgbm",
}

# XGBoost's defaults for min_child_weight and reg_lambda (see the module docstring).
XGB_MIN_CHILD_WEIGHT = 1.0
XGB_REG_LAMBDA = 1.0

# The KServe model server that serves each family (W2 onwards).
KSERVE_RUNTIME: dict[ModelKind, str] = {
    "lr": "sklearnserver",
    "rf": "sklearnserver",
    "hgb": "sklearnserver",
    "xgb": "xgbserver",
    "lgbm": "lgbserver",
}


def build(kind: ModelKind, categorical: NDArray[np.bool_], seed: int, n_jobs: int) -> Classifier:
    cat_idx = [int(i) for i in np.flatnonzero(categorical)]
    num_idx = [int(i) for i in np.flatnonzero(~categorical)]
    if kind == "lr":
        parts: list[tuple[str, Any, list[int]]] = []
        if cat_idx:
            parts.append(
                (
                    "cat",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore"),
                    ),
                    cat_idx,
                )
            )
        if num_idx:
            parts.append(
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_idx)
            )
        return Pipeline(
            [
                ("encode", ColumnTransformer(parts)),
                ("model", LogisticRegression(max_iter=5000, random_state=seed)),
            ]
        )
    if kind == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs)
    if kind == "hgb":
        hgb_args: dict[str, Any] = {"categorical_features": categorical} if cat_idx else {}
        # HGB has no minimum-hessian parameter; the L2 penalty bounds the leaf values.
        return HistGradientBoostingClassifier(
            l2_regularization=XGB_REG_LAMBDA, random_state=seed, **hgb_args
        )
    if kind == "xgb":
        return XGBClassifier(tree_method="hist", random_state=seed, n_jobs=n_jobs)
    if kind == "lgbm":
        return LGBMClassifier(
            min_child_weight=XGB_MIN_CHILD_WEIGHT,
            reg_lambda=XGB_REG_LAMBDA,
            random_state=seed,
            n_jobs=n_jobs,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    raise ValueError(f"unknown model kind {kind!r}")


def fit(
    model: Classifier,
    kind: ModelKind,
    X: NDArray[np.float64],
    y: NDArray[np.int8],
    categorical: NDArray[np.bool_],
) -> Classifier:
    if kind == "lgbm":
        cat_idx = [int(i) for i in np.flatnonzero(categorical)]
        return model.fit(X, y, categorical_feature=cat_idx if cat_idx else "auto")
    return model.fit(X, y)


def positive_index(model: Classifier) -> int:
    classes = [int(c) for c in model.classes_]
    return classes.index(1)


def positive_scores(model: Classifier, X: NDArray[np.float64]) -> NDArray[np.floating[Any]]:
    """P(positive) in the model's native dtype (XGBoost returns float32)."""
    proba = model.predict_proba(X)
    return np.asarray(proba)[:, positive_index(model)]
