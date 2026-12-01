"""Build the tabular corpus: train, choose thresholds, log to MLflow, write golden sets.

Each model is logged with its native MLflow flavor, the way a team on Charmed Kubeflow would
log it from a notebook or a pipeline step, and with a requirements file pinned to the
training environment. The flavor decides the artifact layout, and the layout decides which
KServe server can load it as-is:

  sklearn  (lr, rf, hgb)  model.pkl (cloudpickle)   sklearnserver loads it directly
  xgboost  (xgb)          model.ubj (native)        xgbserver loads it directly
  lightgbm (lgbm)         model.pkl (sklearn API)   lgbserver needs model.bst (serving/staging.py)

Serialization is set explicitly. Since MLflow 3.x the sklearn and LightGBM flavors default to
skops (``model.skops``), and KServe 0.17's sklearnserver only loads ``.joblib``, ``.pkl`` and
``.pickle`` files. Charmed Kubeflow pairs MLflow 3.15 with KServe 0.17, so a model logged with
default settings may not be servable by sklearnserver at all (see docs/corpus.md, lead L1).
The corpus uses cloudpickle, MLflow's previous default, so that one artifact can go down
every path and RQ1 measures numerics, not file formats.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm as mlflow_lightgbm
import mlflow.sklearn as mlflow_sklearn
import mlflow.xgboost as mlflow_xgboost
import numpy as np
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from parity import datasets, lock, models, provenance, thresholds
from parity.config import Corpus, ModelKind, TabularDataset
from parity.workspace import ModelRecord, Workspace

REQUIREMENTS: dict[str, list[str]] = {
    "sklearn": ["mlflow", "scikit-learn", "numpy", "scipy", "cloudpickle"],
    "xgboost": ["mlflow", "xgboost", "scikit-learn", "numpy", "scipy"],
    "lightgbm": ["mlflow", "lightgbm", "scikit-learn", "numpy", "scipy", "cloudpickle"],
}

Log = Callable[[str], None]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _primitive_params(model: Any) -> dict[str, Any]:
    params = model.get_params(deep=True)
    return {k: v for k, v in params.items() if isinstance(v, int | float | str | bool) or v is None}


def _log_model(flavor: str, model: Any, signature: Any) -> Any:
    reqs = provenance.pinned(REQUIREMENTS[flavor])
    if flavor == "sklearn":
        return mlflow_sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format=mlflow_sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            signature=signature,
            pip_requirements=reqs,
        )
    if flavor == "xgboost":
        # "ubj" (Universal Binary JSON) is a file xgbserver can load. It is also MLflow
        # 3.15's default; it is set explicitly so a change of default can't move the corpus.
        return mlflow_xgboost.log_model(
            xgb_model=model,
            name="model",
            model_format="ubj",
            signature=signature,
            pip_requirements=reqs,
        )
    if flavor == "lightgbm":
        return mlflow_lightgbm.log_model(
            lgb_model=model,
            name="model",
            serialization_format="cloudpickle",
            signature=signature,
            pip_requirements=reqs,
        )
    raise ValueError(f"unknown flavor {flavor!r}")


def prepare_dataset(
    corpus: Corpus,
    spec: TabularDataset,
    ws: Workspace,
    lock_path: Path,
    update_lock: bool,
) -> tuple[datasets.EncodedDataset, datasets.Split, str]:
    """Fetch, encode, split, write the golden set, and check everything against the lock."""
    frame, source = datasets.fetch(spec, ws.cache / "openml")
    ds = datasets.encode(frame, spec, source)
    sp, status = materialize(corpus, spec, ds, ws, lock_path, update_lock)
    return ds, sp, status


def materialize(
    corpus: Corpus,
    spec: TabularDataset,
    ds: datasets.EncodedDataset,
    ws: Workspace,
    lock_path: Path,
    update_lock: bool,
) -> tuple[datasets.Split, str]:
    """Split an encoded dataset, lock its hashes, and write its schema and golden set."""
    sp = datasets.split(ds, corpus.splits, corpus.seed, corpus.golden_rows_for(spec))
    source = ds.source
    entry = {
        "openml_id": source.get("openml_id"),
        "openml_version": source.get("openml_version"),
        "openml_md5": source.get("openml_md5"),
        "rows": ds.n_rows,
        "features": len(ds.feature_names),
        "categorical_features": len(ds.categorical_indices),
        "missing_cells": int(np.isnan(ds.X).sum()),
        "rows_with_missing": int(np.isnan(ds.X).any(axis=1).sum()),
        "positive_rate": round(float(ds.y.mean()), 6),
        "encoded_sha256": ds.content_sha256(),
        "split_sizes": [len(sp.train), len(sp.calibration), len(sp.test)],
        "golden_rows": len(sp.golden),
        "golden_ids_sha256": datasets.ids_sha256(sp.golden),
    }
    status = lock.check_and_update(lock_path, "tabular", spec.name, entry, update_lock)

    out = ws.corpus_dir(spec.name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "schema.json").write_text(json.dumps(ds.schema(), indent=2) + "\n")
    datasets.golden_frame(ds, sp.golden).to_parquet(out / "golden.parquet", index=False)
    return sp, status


def train_one(
    corpus: Corpus,
    spec: TabularDataset,
    kind: ModelKind,
    ds: datasets.EncodedDataset,
    sp: datasets.Split,
    ws: Workspace,
    n_jobs: int,
) -> ModelRecord:
    seed = datasets.dataset_seed(corpus.seed, spec.name)
    X_train, y_train = ds.X[sp.train], ds.y[sp.train]
    X_cal, y_cal = ds.X[sp.calibration], ds.y[sp.calibration]
    X_test, y_test = ds.X[sp.test], ds.y[sp.test]

    model = models.build(kind, ds.categorical, seed=seed, n_jobs=n_jobs)
    models.fit(model, kind, X_train, y_train, ds.categorical)

    cal_scores = models.positive_scores(model, X_cal)
    alert_rate = spec.alert_rate if spec.alert_rate is not None else float(y_train.mean())
    th = thresholds.choose(cal_scores, y_cal, corpus.cost_ratio_for(spec), alert_rate)

    test_scores = np.asarray(models.positive_scores(model, X_test), dtype=np.float64)
    metrics = {
        "test_roc_auc": float(roc_auc_score(y_test, test_scores)),
        "test_average_precision": float(average_precision_score(y_test, test_scores)),
        "test_log_loss": float(log_loss(y_test, np.clip(test_scores, 1e-15, 1 - 1e-15))),
        "test_brier": float(brier_score_loss(y_test, test_scores)),
    }

    flavor = models.FLAVOR[kind]
    signature = infer_signature(X_cal[:20], model.predict(X_cal[:20]))
    with mlflow.start_run(
        experiment_id=ws.experiment(spec.name), run_name=f"{spec.name}/{kind}"
    ) as run:
        mlflow.set_tags(
            {
                "parity.corpus_version": str(corpus.version),
                "parity.dataset": spec.name,
                "parity.model": kind,
                "parity.kserve_runtime": models.KSERVE_RUNTIME[kind],
            }
        )
        mlflow.log_params(
            {
                "dataset": spec.name,
                "openml_id": spec.openml_id,
                "model": kind,
                "seed": seed,
                "n_train": len(sp.train),
                "n_calibration": len(sp.calibration),
                "n_test": len(sp.test),
                "n_golden": len(sp.golden),
                # repr keeps every digit: these exact numbers decide every row.
                **{f"threshold.{p}": repr(v) for p, v in th.as_dict().items()},
                "cost_ratio": th.cost_ratio,
                "alert_rate": th.alert_rate,
            }
        )
        mlflow.log_params({f"hp.{k}": v for k, v in _primitive_params(model).items()})
        mlflow.log_metrics(metrics)
        mlflow.log_dict(th.model_dump(), "thresholds.json")
        mlflow.log_dict(provenance.environment(), "environment.json")
        info = _log_model(flavor, model, signature)
        logged = mlflow.get_logged_model(info.model_id)

    return ModelRecord(
        task="tabular",
        dataset=spec.name,
        model=kind,
        flavor=flavor,
        runtime=models.KSERVE_RUNTIME[kind],
        model_uri=info.model_uri,
        model_id=info.model_id,
        run_id=run.info.run_id,
        artifact_location=logged.artifact_location,
        golden_path=str((ws.corpus_dir(spec.name) / "golden.parquet").resolve()),
        n_golden=len(sp.golden),
        thresholds=th,
        metrics=metrics,
        built_at=_now(),
    )


def build_tabular(
    corpus: Corpus,
    ws: Workspace,
    lock_path: Path,
    dataset_names: list[str] | None,
    kinds: list[ModelKind] | None,
    update_lock: bool,
    log: Log,
) -> list[ModelRecord]:
    ws.init()
    n_jobs = os.cpu_count() or 1
    specs = [corpus.dataset(n) for n in dataset_names] if dataset_names else corpus.datasets
    built: list[ModelRecord] = []
    for spec in specs:
        ds, sp, status = prepare_dataset(corpus, spec, ws, lock_path, update_lock)
        log(
            f"[bold]{spec.name}[/]: {ds.n_rows} rows x {len(ds.feature_names)} features, "
            f"{len(sp.golden)} golden rows (lock: {status})"
        )
        for kind in kinds or corpus.models:
            record = train_one(corpus, spec, kind, ds, sp, ws, n_jobs)
            ws.upsert(record)
            built.append(record)
            log(
                f"  {kind:<5} ROC-AUC {record.metrics['test_roc_auc']:.4f}  "
                f"AP {record.metrics['test_average_precision']:.4f}  -> {record.model_uri}"
            )
    return built
