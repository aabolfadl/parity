"""The fidelity gate as Kubeflow Pipelines v2 components, and a pipeline that uses it.

    uv run --no-project --with "kfp[kubernetes]==2.16.1" python pipelines/pipeline.py [--check]

compiles the YAML files next to this one (``--check`` fails if any is out of date).

(kfp needs protobuf < 7 and the repository's gRPC stubs need 7, so kfp is not a dependency of
the project: the components import parity inside the pod, never at compile time.)

Components, each compiled to its own YAML so a pipeline can load it by URL:

  fidelity_gate      replays a gate bundle through an endpoint and judges the decisions. It
                     always succeeds and returns ``passed``, so its Markdown report and metrics
                     are kept when the gate fails (KFP drops a failed step's output artifacts)
  require_fidelity   fails the run when the gate did not pass; promotion runs after it

The example pipeline, ``gated_deploy``, trains a logistic regression on UCI Adult, validates it
(thresholds frozen on a calibration split, a 5,000-row golden set), logs the model and the
bundle to the profile's MLflow, deploys an InferenceService one of three ways, gates it, and
gives the MLflow version an alias only if the gate passes:

  mode=proba    modelFormat sklearn with PREDICT_PROBA=true: the faithful deployment
  mode=default  modelFormat sklearn as Charmed Kubeflow's runtime serves it by default: labels
  mode=v2       protocolVersion v2: Charmed Kubeflow 1.11 picks MLServer 1.5.0 (scikit-learn
                1.4.1), whose predict_proba on a 1.5.2 logistic regression is sigmoid(2d)

MLflow access follows the Charmed Kubeflow way: two pod labels select the PodDefaults the
mlflow-server charm sends to every profile namespace (tracking URI, S3 endpoint, credentials),
so no credential is written into the pipeline. The InferenceService uses the
``kserve-controller-s3`` service account resource-dispatcher creates in every profile.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

from kfp import compiler, dsl, kubernetes
from kfp.dsl import Artifact, Input, Markdown, Metrics, Model, Output

REPOSITORY = "https://github.com/aabolfadl/parity"
# The commit the components install (a tag once released). PARITY_REF picks another commit;
# PARITY_PACKAGE replaces the pip requirement altogether (a local path, to test unpushed code).
PINNED = "b45178dfc1d1bbc922bfa707694a106f63687562"
REF = os.environ.get("PARITY_REF", PINNED)
PARITY = os.environ.get("PARITY_PACKAGE", f"serving-parity @ {REPOSITORY}/archive/{REF}.tar.gz")
BASE_IMAGE = "python:3.11-slim"  # the Python the KServe 0.17 servers run
# The model library the KServe 0.17 sklearnserver loads with, and the MLflow client of the
# mlflow-server on the Charmed Kubeflow 1.11 track. SQLAlchemy 2.1 removed a class mlflow 2.22.4
# imports for its SQL stores.
SKLEARN = "scikit-learn==1.5.2"
MLFLOW = ["mlflow==2.22.4", "boto3>=1.35", "sqlalchemy>=1.4,<2.1"]
PODDEFAULT_LABELS = {"mlflow-server-minio": "true", "access-minio": "true"}

ADULT = "https://data.openml.org/datasets/0000/1590/dataset_1590.pq"  # OpenML 1590, version 2


# ---------------------------------------------------------------------------- the gate


@dsl.component(base_image=BASE_IMAGE, packages_to_install=[PARITY])
def fidelity_gate(
    bundle: Input[Artifact],
    url: str,
    model_name: str,
    report: Output[Markdown],
    metrics: Output[Metrics],
    host: str = "",
    outputs: str = "",
    wire: str = "",
    max_flips: int = 0,
    max_failed_rows: int = 0,
) -> NamedTuple("GateOutputs", [("passed", bool), ("summary", str)]):
    """Replay the bundle's golden set through the endpoint; compare every decision with the
    validated one at every frozen operating point. ``host`` is sent as the Host header (an
    InferenceService behind Knative's local gateway); ``outputs`` names V2 outputs to ask for,
    comma-separated (predict_proba, for MLServer)."""
    import json
    from collections import namedtuple
    from pathlib import Path

    from parity import gate

    result = gate.check(
        gate.load_bundle(bundle.path),
        url,
        model_name,
        wire=wire or None,
        headers={"Host": host} if host else None,
        outputs=tuple(o for o in outputs.split(",") if o) or None,
        tolerance=gate.Tolerance(max_flips=max_flips, max_failed_rows=max_failed_rows),
    )
    text = result.to_markdown()
    print(text)
    Path(report.path).write_text(text)
    metrics.log_metric("rows", result.rows)
    metrics.log_metric("rows_failed", result.rows_failed)
    metrics.log_metric("rows_changed", result.rows_changed)
    metrics.log_metric("mae", result.mae if result.mae is not None else -1.0)
    for name, point in result.operating_points.items():
        metrics.log_metric(f"flips_{name}", point.flips)
        if point.alert_churn is not None:
            metrics.log_metric(f"alert_churn_{name}", round(point.alert_churn, 6))
        if point.cost_served is not None and point.cost_reference is not None:
            metrics.log_metric(f"cost_delta_{name}", point.cost_served - point.cost_reference)
    flips = ", ".join(f"{k} {p.flips}" for k, p in result.operating_points.items())
    summary = (
        f"{'PASS' if result.passed else 'FAIL'}: {result.rows_changed} of {result.rows} golden "
        f"rows would not get the validated decision (flips: {flips}; "
        f"{result.rows_failed} refused)"
    )
    report.metadata["report"] = json.loads(json.dumps(result.to_dict(), default=str))
    return namedtuple("GateOutputs", ["passed", "summary"])(result.passed, summary)


@dsl.component(base_image=BASE_IMAGE)
def require_fidelity(passed: bool, summary: str):
    """Fail the run, loudly, when the deployed model doesn't make the validated decisions."""
    if not passed:
        raise SystemExit(f"not promoted: {summary}")
    print(summary)


# ---------------------------------------------------------------------------- the example


@dsl.component(base_image=BASE_IMAGE, packages_to_install=[PARITY, SKLEARN, *MLFLOW])
def train_and_validate(
    data_url: str,
    target: str,
    positive: str,
    cost_ratio: float,
    golden_rows: int,
    seed: int,
    experiment_name: str,
    bundle: Output[Artifact],
    model: Output[Model],
) -> NamedTuple("TrainOutputs", [("run_id", str), ("storage_uri", str)]):
    """Train, choose the operating points on a calibration split, and write the gate bundle:
    a golden set drawn from the test split, the validated scores and the frozen thresholds.
    Model and bundle go to MLflow (the bundle under fidelity/) and to the pipeline."""
    from collections import namedtuple

    import joblib
    import mlflow
    import mlflow.sklearn
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    from parity import gate, thresholds

    frame = pd.read_parquet(data_url)
    y = (frame[target].astype(str) == positive).to_numpy(dtype=np.int8)
    columns = [c for c in frame.columns if c != target]
    # A served model sees numbers: categories become codes (sorted vocabulary), missing is NaN.
    X = np.empty((len(frame), len(columns)), dtype=np.float64)
    categorical = []
    for j, col in enumerate(columns):
        s = frame[col]
        if pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype):
            X[:, j] = s.to_numpy(dtype=np.float64, na_value=np.nan)
            continue
        values = s.astype("string")
        codes = pd.Categorical(values, categories=sorted(values.dropna().unique())).codes
        X[:, j] = np.where(codes < 0, np.nan, codes)
        categorical.append(j)
    numeric = [j for j in range(len(columns)) if j not in categorical]

    ids = np.arange(len(y))
    train, rest = train_test_split(ids, train_size=0.6, stratify=y, random_state=seed)
    cal, test = train_test_split(rest, train_size=0.5, stratify=y[rest], random_state=seed)
    rng = np.random.default_rng(seed)
    golden = np.sort(rng.choice(test, size=min(golden_rows, len(test)), replace=False))

    est = Pipeline(
        [
            (
                "encode",
                ColumnTransformer(
                    [
                        (
                            "cat",
                            make_pipeline(
                                SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore"),
                            ),
                            categorical,
                        ),
                        (
                            "num",
                            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                            numeric,
                        ),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=5000, random_state=seed)),
        ]
    ).fit(X[train], y[train])

    def scores(rows):
        return est.predict_proba(X[rows])[:, 1]

    frozen = thresholds.choose(scores(cal), y[cal], cost_ratio, float(y[train].mean()))
    validated = gate.Bundle(
        row_ids=golden,
        X=X[golden],
        reference=scores(golden),
        thresholds=frozen.as_dict(),
        feature_names=[str(c) for c in columns],
        labels=y[golden],
        positive_index=1,
        expected_outputs=2,
        cost_ratio=cost_ratio,
        meta={"dataset": data_url, "model": "logistic regression"},
    )
    gate.write_bundle(validated, bundle.path)
    joblib.dump(est, model.path)
    auc = float(roc_auc_score(y[test], scores(test)))

    mlflow.set_experiment(experiment_name)
    with mlflow.start_run() as run:
        mlflow.log_params({"data_url": data_url, "seed": seed, "cost_ratio": cost_ratio})
        points = {f"threshold_{k}": v for k, v in frozen.as_dict().items()}
        mlflow.log_metrics({"test_roc_auc": auc, **points})
        mlflow.sklearn.log_model(
            est,
            artifact_path="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_PICKLE,
            pyfunc_predict_fn="predict_proba",
        )
        gate.log_bundle(validated)  # fidelity/: what a gate needs, next to the model
        storage_uri = mlflow.get_artifact_uri("model")
    print(f"test ROC AUC {auc:.4f}; thresholds {frozen.as_dict()}; model {storage_uri}")
    return namedtuple("TrainOutputs", ["run_id", "storage_uri"])(run.info.run_id, storage_uri)


@dsl.component(base_image=BASE_IMAGE, packages_to_install=["kubernetes>=30,<32"])
def deploy(name: str, storage_uri: str, mode: str, timeout_s: int = 900) -> NamedTuple(
    "DeployOutputs", [("url", str), ("host", str), ("outputs", str)]
):
    """(Re)create the InferenceService in this namespace and wait until it is Ready."""
    import time
    from collections import namedtuple
    from pathlib import Path

    from kubernetes import client, config
    from kubernetes.client.rest import ApiException

    config.load_incluster_config()
    namespace = Path("/var/run/secrets/kubernetes.io/serviceaccount/namespace").read_text().strip()
    model = {"modelFormat": {"name": "sklearn"}, "storageUri": storage_uri}
    if mode == "proba":
        model["env"] = [{"name": "PREDICT_PROBA", "value": "true"}]
    elif mode == "v2":
        model["protocolVersion"] = "v2"
    elif mode != "default":
        raise ValueError(f"unknown mode {mode!r}: proba, default or v2")
    body = {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "annotations": {"sidecar.istio.io/inject": "false"},
            "labels": {"app.kubernetes.io/managed-by": "parity-gated-deploy"},
        },
        "spec": {
            "predictor": {
                "serviceAccountName": "kserve-controller-s3",
                "minReplicas": 1,
                "maxReplicas": 1,
                "model": model,
            }
        },
    }
    api = client.CustomObjectsApi()
    group, version, plural = "serving.kserve.io", "v1beta1", "inferenceservices"
    try:
        api.delete_namespaced_custom_object(group, version, namespace, plural, name)
        while True:
            api.get_namespaced_custom_object(group, version, namespace, plural, name)
            time.sleep(2)
    except ApiException as e:
        if e.status != 404:
            raise
    api.create_namespaced_custom_object(group, version, namespace, plural, body)
    status: dict = {}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        obj = api.get_namespaced_custom_object(group, version, namespace, plural, name)
        status = obj.get("status", {})
        ready = [c for c in status.get("conditions", []) if c.get("type") == "Ready"]
        if ready and ready[0].get("status") == "True":
            host = status["address"]["url"].removeprefix("http://")
            print(f"{name} is Ready: {host}")
            return namedtuple("DeployOutputs", ["url", "host", "outputs"])(
                "http://knative-local-gateway.kubeflow.svc.cluster.local",
                host,
                "predict_proba" if mode == "v2" else "",
            )
        time.sleep(5)
    raise SystemExit(f"{name} was not Ready after {timeout_s} s: {status}")


@dsl.component(base_image=BASE_IMAGE, packages_to_install=MLFLOW)
def promote(run_id: str, registered_model_name: str, alias: str) -> str:
    """Register the gated model and point the alias at it."""
    import mlflow

    version = mlflow.register_model(f"runs:/{run_id}/model", registered_model_name).version
    mlflow.MlflowClient().set_registered_model_alias(registered_model_name, alias, version)
    print(f"{registered_model_name} version {version} is now @{alias}")
    return str(version)


@dsl.pipeline(
    name="parity-gated-deploy",
    description="Train, validate, deploy on KServe, and promote only if the deployed model "
    "makes the validated decisions.",
)
def gated_deploy(
    mode: str = "proba",
    isvc_name: str = "adult-lr",
    data_url: str = ADULT,
    target: str = "class",
    positive: str = ">50K",
    cost_ratio: float = 5.0,
    golden_rows: int = 5000,
    seed: int = 20261121,
    max_flips: int = 0,
    experiment_name: str = "parity-gated-deploy",
    registered_model_name: str = "adult-lr",
    alias: str = "production",
):
    trained = train_and_validate(
        data_url=data_url,
        target=target,
        positive=positive,
        cost_ratio=cost_ratio,
        golden_rows=golden_rows,
        seed=seed,
        experiment_name=experiment_name,
    )
    trained.set_display_name("train and validate").set_caching_options(False)
    trained.set_cpu_request("1").set_memory_request("2Gi")

    deployed = deploy(name=isvc_name, storage_uri=trained.outputs["storage_uri"], mode=mode)
    deployed.set_display_name("deploy InferenceService").set_caching_options(False)

    gate = fidelity_gate(
        bundle=trained.outputs["bundle"],
        url=deployed.outputs["url"],
        host=deployed.outputs["host"],
        model_name=isvc_name,
        outputs=deployed.outputs["outputs"],
        max_flips=max_flips,
    )
    gate.set_display_name("fidelity gate").set_caching_options(False)

    required = require_fidelity(passed=gate.outputs["passed"], summary=gate.outputs["summary"])
    required.set_display_name("require fidelity").set_caching_options(False)

    promoted = promote(
        run_id=trained.outputs["run_id"],
        registered_model_name=registered_model_name,
        alias=alias,
    ).after(required)
    promoted.set_display_name("promote").set_caching_options(False)

    for task in (trained, promoted):
        for key, value in PODDEFAULT_LABELS.items():
            kubernetes.add_pod_label(task, key, value)


HERE = Path(__file__).parent
OUTPUTS = {
    "fidelity_gate.yaml": fidelity_gate,
    "require_fidelity.yaml": require_fidelity,
    "gated_deploy.yaml": gated_deploy,
}


def compile_all(directory: Path) -> list[Path]:
    paths = []
    for name, spec in OUTPUTS.items():
        path = directory / name
        compiler.Compiler().compile(spec, str(path))
        paths.append(path)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile the components and the pipeline.")
    parser.add_argument("--check", action="store_true", help="fail if a compiled file is stale")
    args = parser.parse_args()
    if not args.check:
        for path in compile_all(HERE):
            print(f"compiled {path.relative_to(HERE.parent)}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        fresh = compile_all(Path(tmp))
        stale = [p.name for p in fresh if p.read_text() != (HERE / p.name).read_text()]
    if stale:
        print(f"out of date: {', '.join(stale)}; run python pipelines/pipeline.py", file=sys.stderr)
        return 1
    print("compiled files are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
