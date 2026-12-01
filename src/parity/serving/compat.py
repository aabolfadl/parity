"""Compatibility probes: can a server load a model logged the way MLflow logs it by default?

Charmed Kubeflow pairs MLflow 3.15 with KServe 0.17. A team that logs a model with MLflow's
defaults and points an InferenceService at the artifact directory gets whatever these probes
record. Each probe trains a small credit-g model, logs it to a throwaway MLflow store
(``<workdir>/compat/``), mounts the artifact directory exactly as logged, and starts the server
from both images. The outcome is one of:

  ready               the server loaded the model
  started, no model   the server found no file it accepts, fell back to "model repository"
                      mode and is up without the model (an InferenceService would never become
                      ready)
  exited              the server crashed while loading (upstream image: the container stops)
  restart loop        the server crashed while loading, and Pebble keeps restarting it (rock:
                      the container stays up, so the failure shows only as never-ready)
  not logged          MLflow refused to log the model with its default settings

Controls (the settings the corpus uses) are included, so a failure is attributable to the
default and not to the probe.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.lightgbm as mlflow_lightgbm
import mlflow.sklearn as mlflow_sklearn
import mlflow.xgboost as mlflow_xgboost
import numpy as np
import pandas as pd
import requests

from parity import datasets, models
from parity.serving import container, staging
from parity.serving.runtimes import IMAGE_SOURCES, ImageSource, runtime
from parity.workspace import Workspace

Log = Callable[[str], None]


@dataclass(frozen=True)
class Probe:
    name: str
    kind: str  # model family
    runtime: str
    settings: str  # how it is logged, in words
    log: Callable[[Any, Any], Any]  # (model, X sample) -> ModelInfo


def _sk(**kw: Any) -> Callable[[Any, Any], Any]:
    return lambda m, X: mlflow_sklearn.log_model(m, name="model", **kw)


def _sk_trusted(m: Any, X: Any) -> Any:
    """What MLflow's error message tells a team to do: trust the types skops flagged."""
    import skops.io  # pyright: ignore[reportMissingImports]

    trusted = skops.io.get_untrusted_types(data=skops.io.dumps(m))
    return mlflow_sklearn.log_model(m, name="model", skops_trusted_types=trusted)


PROBES: tuple[Probe, ...] = (
    Probe("sklearn-defaults", "lr", "sklearnserver", "mlflow.sklearn defaults (skops)", _sk()),
    Probe(
        "sklearn-defaults-forest",
        "rf",
        "sklearnserver",
        "mlflow.sklearn defaults (skops), random forest",
        _sk(),
    ),
    Probe(
        "sklearn-skops-trusted",
        "lr",
        "sklearnserver",
        "skops, with the skops_trusted_types MLflow's error asks for",
        _sk_trusted,
    ),
    Probe(
        "sklearn-cloudpickle",
        "lr",
        "sklearnserver",
        "serialization_format=cloudpickle (the corpus)",
        _sk(serialization_format=mlflow_sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE),
    ),
    Probe(
        "xgboost-defaults",
        "xgb",
        "xgbserver",
        "mlflow.xgboost defaults (model.ubj)",
        lambda m, X: mlflow_xgboost.log_model(m, name="model"),
    ),
    Probe(
        "xgboost-input-example",
        "xgb",
        "xgbserver",
        "defaults + input_example",
        lambda m, X: mlflow_xgboost.log_model(m, name="model", input_example=X[:2]),
    ),
    Probe(
        "lightgbm-defaults",
        "lgbm",
        "lgbserver",
        "mlflow.lightgbm defaults (skops)",
        lambda m, X: mlflow_lightgbm.log_model(m, name="model"),
    ),
)


def _train(ws: Workspace, kind: str) -> tuple[Any, np.ndarray]:
    schema = json.loads((ws.corpus_dir("credit-g") / "schema.json").read_text())
    golden = pd.read_parquet(ws.corpus_dir("credit-g") / "golden.parquet")
    X = datasets.golden_matrix(golden, schema["feature_names"])
    y = golden["label"].to_numpy()
    categorical = np.array(schema["categorical"])
    model = models.build(kind, categorical, seed=0, n_jobs=1)  # pyright: ignore[reportArgumentType]
    models.fit(model, kind, X, y, categorical)  # pyright: ignore[reportArgumentType]
    return model, X


def _error_line(logs: str) -> str:
    keep = [
        line.strip()
        for line in logs.splitlines()
        if any(k in line for k in ("Error", "Exception", "More than one", "failed to"))
    ]
    return keep[-1][:300] if keep else ""


def _start(image: str, rt_name: str, model_dir: Path, timeout: float) -> tuple[str, str]:
    rt = runtime(rt_name)
    server = container.ServerContainer(image, rt.args("probe"), rt.env("native"), model_dir)
    with server:
        try:
            server.wait_ready("probe", timeout=timeout)
            return "ready", ""
        except container.ServerFailedError:
            logs = server.logs()
            if server.running():
                try:
                    live = requests.get(f"{server.base_url}/v2/health/live", timeout=2)
                    up = live.status_code == 200
                except requests.RequestException:
                    up = False
                if up:
                    return "started, no model", _error_line(logs)
                if "stopped unexpectedly" in logs:
                    return "restart loop", _error_line(logs)
            return "exited", _error_line(logs)


def run(
    ws: Workspace,
    sources: tuple[ImageSource, ...] = IMAGE_SOURCES,
    log: Log = print,
    timeout: float = 60,
) -> pd.DataFrame:
    ws.init()
    out_dir = ws.root / "compat"
    out_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(out_dir / 'mlflow.db').resolve()}")
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name("compat")
    exp_id = (
        exp.experiment_id
        if exp is not None
        else client.create_experiment(
            "compat", artifact_location=(out_dir / "mlartifacts").resolve().as_uri()
        )
    )
    quiet = logging.getLogger("mlflow")
    level = quiet.level
    quiet.setLevel(logging.ERROR)
    rows: list[dict[str, Any]] = []
    try:
        for probe in PROBES:
            rt = runtime(probe.runtime)
            model, X = _train(ws, probe.kind)
            base = {"probe": probe.name, "logged with": probe.settings, "server": rt.name}
            try:
                with mlflow.start_run(experiment_id=exp_id, run_name=probe.name):
                    info = probe.log(model, X)
            except Exception as e:  # MLflow refusing to log is the result
                for source in sources:
                    rows.append(
                        base
                        | {
                            "image": source,
                            "artifact files": "-",
                            "outcome": "not logged",
                            "detail": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}",
                        }
                    )
                log(f"  {probe.name}: [yellow]not logged[/]")
                continue
            loc = mlflow.get_logged_model(info.model_id).artifact_location
            model_dir = Path(loc.removeprefix("file://"))
            files = [f.name for f in staging.candidate_files(model_dir, rt)]
            for source in sources:
                image = rt.images[source]
                container.ensure_image(image, pull=False)
                outcome, detail = _start(image, rt.name, model_dir, timeout)
                rows.append(
                    base
                    | {
                        "image": source,
                        "artifact files": ", ".join(sorted(p.name for p in model_dir.iterdir())),
                        "files the server accepts": ", ".join(files) or "none",
                        "outcome": outcome,
                        "detail": detail,
                    }
                )
                log(f"  {probe.name} on {source}: {outcome}")
    finally:
        quiet.setLevel(level)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "compatibility.csv", index=False)
    return frame
