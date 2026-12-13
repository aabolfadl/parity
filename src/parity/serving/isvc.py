"""The InferenceService path: the corpus served by Charmed Kubeflow itself.

Run where ``kubectl`` talks to the cluster and ClusterIPs are reachable (a node of the cluster)::

    parity isvc --namespace <profile> --variant v1 --variant v2 --variant mlflow

For each model and each *variant* (one way a user can declare the InferenceService), parity
uploads the model to the profile's MinIO, applies the InferenceService, waits until it is
Ready, records which runtime and image Charmed Kubeflow chose, replays the golden set through
Knative's local gateway, and deletes it. The InferenceService follows Charmed Kubeflow's
documentation and UATs: ``serviceAccountName: kserve-controller-s3`` (resource-dispatcher puts it
in every profile namespace, with the MinIO credentials the storage initializer uses), no Istio
sidecar on the predictor, one replica, and no resources override, so the ClusterServingRuntime's
1 CPU and 2 GiB apply. No runtime is named: KServe chooses, as it does for a user.

Variants:

  v1      modelFormat <native>, KServe's default protocol (v1): the format's KServe server.
          A scikit-learn model twice: with PREDICT_PROBA=true (method proba) and without
          (predict). Replayed over V1, V2 FP64 and V2 FP32: the server answers both protocols
  v2      modelFormat <native>, protocolVersion v2. On Charmed Kubeflow 1.11 KServe picks
          MLServer 1.5.0 (priority 2 beats the KServe servers' 1). MLServer chooses outputs per
          request, so one InferenceService answers both 'predict' and 'predict_proba'
  mlflow  modelFormat mlflow, protocolVersion v2: MLServer's MLflow runtime with the MLflow
          artifact as logged; it returns what mlflow.pyfunc's predict returns

Requests reach Knative's local gateway (``knative-local-gateway`` in the ``kubeflow`` namespace)
with the InferenceService's cluster-local host name as the Host header: the route a notebook's
request takes, without the user-facing ingress and its Dex authentication. gRPC is not
replayed here: neither Charmed Kubeflow's nor upstream KServe's ClusterServingRuntimes for
these formats list ``grpc-v2``, and KServe refuses the InferenceService.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import requests

from parity import provenance
from parity.serving import container, replay, staging
from parity.serving.cluster import ObjectStore, kubectl, kubectl_json, service_ip
from parity.serving.paths import ImageSource, Method, Server, ServingPath
from parity.serving.protocol import PAIR_SEPARATOR, RequestConfig, text_instances
from parity.serving.runtimes import RUNTIMES
from parity.workspace import ModelRecord, Workspace

Log = Callable[[str], None]
VariantName = Literal["v1", "v2", "mlflow", "hf"]
VARIANTS: tuple[VariantName, ...] = ("v1", "v2", "mlflow", "hf")
GATEWAY = ("knative-local-gateway", "kubeflow")

_DATASET = {
    "credit-g": "cg",
    "bank-marketing": "bm",
    "credit-default": "cd",
    "give-me-some-credit": "gm",
    "adult": "ad",
    "creditcard-fraud": "cf",
    "sst2-distilbert": "s2",
    "mnli-deberta-xsmall": "mn",
}
_MODEL = {
    "distilbert-base-uncased-finetuned-sst-2-english": "dbert",
    "nli-deberta-v3-xsmall": "deb3",
}
_FORMAT = {"sklearn": "sklearn", "xgboost": "xgboost", "lightgbm": "lightgbm"}
REST_V1_WIRES = ("v1", "v2-fp64", "v2-fp32")
REST_V2_WIRES = ("v2-fp64", "v2-fp32")


@dataclass(frozen=True)
class Variant:
    """One InferenceService for one model: how it is declared, and how it is asked."""

    name: str  # the InferenceService name
    kind: VariantName
    model_format: str
    protocol_version: str | None
    layout: Literal["staged", "mlflow"]  # which directory the storageUri points at
    env: tuple[tuple[str, str], ...]
    asks: tuple[tuple[Method, tuple[str, ...]], ...]  # (method, V2 output names) per replay
    wires: tuple[str, ...]
    args: tuple[str, ...] = ()  # server flags (huggingfaceserver's output switches)


def variants_for(record: ModelRecord, kinds: Sequence[VariantName]) -> list[Variant]:
    if record.task == "text":
        if "hf" not in kinds:
            return []
        base = f"p-{_DATASET[record.dataset]}-{_MODEL[record.model]}"
        flags = dict(RUNTIMES["huggingfaceserver"].method_args)
        return [
            Variant(
                f"{base}-{m[:3]}",
                "hf",
                "huggingface",
                None,
                "staged",
                (),
                ((m, ()),),
                ("v1",),
                flags.get(m, ()),
            )
            for m in ("label", "proba", "logits")
        ]
    fmt = _FORMAT[record.flavor]
    base = f"p-{_DATASET[record.dataset]}-{record.model}"
    out: list[Variant] = []
    if "v1" in kinds:
        if fmt == "sklearn":
            out.append(
                Variant(f"{base}-v1p", "v1", fmt, None, "staged", (("PREDICT_PROBA", "true"),),
                        (("proba", ()),), REST_V1_WIRES)
            )  # fmt: skip
            out.append(
                Variant(f"{base}-v1d", "v1", fmt, None, "staged", (), (("predict", ()),),
                        REST_V1_WIRES)
            )  # fmt: skip
        else:
            out.append(
                Variant(f"{base}-v1", "v1", fmt, None, "staged", (), (("native", ()),),
                        REST_V1_WIRES)
            )  # fmt: skip
    if "v2" in kinds:
        asks: tuple[tuple[Method, tuple[str, ...]], ...] = (
            (("native", ()),)
            if fmt == "lightgbm"
            else (("predict", ()), ("proba", ("predict_proba",)))
        )
        out.append(Variant(f"{base}-v2", "v2", fmt, "v2", "staged", (), asks, REST_V2_WIRES))
    if "mlflow" in kinds:
        out.append(
            Variant(f"{base}-mlf", "mlflow", "mlflow", "v2", "mlflow", (), (("predict", ()),),
                    REST_V2_WIRES)
        )  # fmt: skip
    return out


def manifest(variant: Variant, namespace: str, storage_uri: str) -> dict[str, Any]:
    model: dict[str, Any] = {
        "modelFormat": {"name": variant.model_format},
        "storageUri": storage_uri,
    }
    if variant.protocol_version:
        model["protocolVersion"] = variant.protocol_version
    if variant.env:
        model["env"] = [{"name": k, "value": v} for k, v in variant.env]
    if variant.args:
        model["args"] = list(variant.args)
    return {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": variant.name,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/part-of": "parity"},
            "annotations": {"sidecar.istio.io/inject": "false"},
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


def wait_ready(name: str, namespace: str, timeout: float) -> tuple[bool, dict[str, Any]]:
    """Until Ready, or until KServe reports it can't be (no runtime, failed to load)."""
    deadline = time.monotonic() + timeout
    obj: dict[str, Any] = {}
    while time.monotonic() < deadline:
        obj = kubectl_json("get", "inferenceservice", name, "-n", namespace)
        status = obj.get("status", {})
        ready = {c["type"]: c for c in status.get("conditions", [])}.get("Ready", {})
        if ready.get("status") == "True":
            return True, obj
        model_state = status.get("modelStatus", {})
        if model_state.get("transitionStatus") in ("InvalidSpec", "BlockedByFailedLoad") or (
            model_state.get("states", {}).get("targetModelState") == "FailedToLoad"
        ):
            return False, obj
        time.sleep(10)
    return False, obj


def describe(name: str, namespace: str) -> dict[str, Any]:
    """What Charmed Kubeflow actually ran: the predictor pod's images, digests, args, env names."""
    pods = kubectl_json(
        "get", "pods", "-n", namespace, "-l", f"serving.kserve.io/inferenceservice={name}"
    )["items"]
    if not pods:
        return {}
    pod = pods[0]
    statuses = {
        s["name"]: s
        for s in pod["status"].get("containerStatuses", [])
        + pod["status"].get("initContainerStatuses", [])
    }
    containers = {
        c["name"]: c for c in pod["spec"]["containers"] + pod["spec"].get("initContainers", [])
    }
    out: dict[str, Any] = {"pod": pod["metadata"]["name"], "node": pod["spec"].get("nodeName")}
    # The same standard-library probe the container path runs, inside the predictor itself:
    # Python, every installed distribution, NumPy's BLAS, the OS release.
    probe = kubectl("exec", "-n", namespace, out["pod"], "-c", "kserve-container", "--",
                    "python", "-c", container._PROBE, check=False, timeout=120)  # fmt: skip
    try:
        out["environment"] = json.loads(probe.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        out["environment"] = None
    for cname in ("kserve-container", "storage-initializer"):
        c, s = containers.get(cname), statuses.get(cname, {})
        if c is None:
            continue
        out[cname] = {
            "image": c["image"],
            "image_id": s.get("imageID"),
            "args": c.get("args"),
            "env": {e["name"]: e.get("value") for e in c.get("env", []) if "value" in e},
            "resources": c.get("resources"),
        }
    return out


def _server(pod: dict[str, Any], record: ModelRecord) -> tuple[Server, ImageSource, str]:
    """Which server answered, from the container that ran: (server, source, runtime name).
    MLServer is recognised by the environment KServe gives it; anything else is the format's
    own KServe server, as the charm's 0.17/stable ClusterServingRuntime deploys it."""
    env = (pod.get("kserve-container") or {}).get("env", {})
    implementation = env.get("MLSERVER_MODEL_IMPLEMENTATION")
    if implementation:
        server: Server = "mlserver-mlflow" if "mlflow" in implementation else "mlserver"
        return server, "upstream", "mlserver"  # seldonio/mlserver, not rebuilt by Canonical
    return "kserve", "rock-stable", record.runtime


_lock = threading.Lock()


def _write(ws: Workspace, path: ServingPath, record: ModelRecord, sidecar: dict[str, Any],
           frame: pd.DataFrame | None) -> None:  # fmt: skip
    out = ws.served_dir(path.id, record.dataset)
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{record.model}.parquet"
    if frame is not None:
        frame.to_parquet(target, index=False)
    elif target.exists():
        target.unlink()
    (out / f"{record.model}.json").write_text(json.dumps(sidecar, indent=2, default=str) + "\n")


def _output_kind(method: Method) -> str:
    return {"predict": "label", "label": "label", "proba": "proba", "native": "score",
            "logits": "logits"}[method]  # fmt: skip


def serve_variant(
    ws: Workspace,
    record: ModelRecord,
    staged: staging.StagedModel,
    variant: Variant,
    namespace: str,
    store: ObjectStore,
    uploads: dict[tuple[str, str], str],
    gateway_ip: str,
    batch_sizes: Sequence[int],
    rows: int | None,
    keep: bool,
    log: Log,
    ready_timeout: float = 900,
) -> list[dict[str, Any]]:
    local = Path(staged.path) if variant.layout == "staged" else staging.artifact_dir(record)
    key = (record.key, variant.layout)
    with _lock:
        if key not in uploads:
            uploads[key] = store.upload_dir(
                local, f"parity/{record.dataset}/{record.model}/{variant.layout}"
            )
        storage_uri = uploads[key]
    spec = manifest(variant, namespace, storage_uri)
    kubectl("apply", "-f", "-", stdin=json.dumps(spec))
    t0 = time.monotonic()
    ready, obj = wait_ready(variant.name, namespace, ready_timeout)
    ready_s = round(time.monotonic() - t0, 1)
    pod = describe(variant.name, namespace)
    server, source, runtime_name = _server(pod, record)
    if record.task == "text":
        golden = pd.read_parquet(record.golden_path)
        schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
        row_ids = golden["row_id"].to_numpy()
        X = text_instances(
            [
                tuple(str(v) for v in r)
                for r in golden[schema["text_fields"]].itertuples(index=False)
            ]
        )
    else:
        row_ids, X = staging.golden_matrix(record, ws)
    if rows is not None:
        row_ids, X = row_ids[:rows], X[:rows]
    host = (obj.get("status", {}).get("address", {}).get("url") or "").removeprefix("http://")
    endpoint = replay.Endpoint(f"http://{gateway_ip}", variant.name, headers=(("Host", host),))
    base = {
        "record": record.model_dump(mode="json"),
        "runtime": runtime_name,
        "image": {
            "source": source,
            "ref": (pod.get("kserve-container") or {}).get("image"),
            "digest": ((pod.get("kserve-container") or {}).get("image_id") or "").rsplit("@", 1)[-1]
            or None,
            "id": (pod.get("kserve-container") or {}).get("image_id"),
        },
        "staged": staged.as_dict(),
        "isvc": {
            "variant": variant.kind,
            "name": variant.name,
            "namespace": namespace,
            "spec": spec["spec"],
            "storage_uri": storage_uri,
            "ready": ready,
            "ready_s": ready_s,
            "status": obj.get("status"),
            "pod": pod,
            "gateway": {"service": "/".join(GATEWAY), "ip": gateway_ip, "host": host},
        },
        "host": provenance.environment(),
    }
    session = requests.Session()
    results: list[dict[str, Any]] = []
    try:
        for method, outputs in variant.asks:
            for wire in variant.wires:
                for batch in batch_sizes:
                    config = RequestConfig.parse(wire, "null", batch)
                    path = ServingPath("isvc", server, source, method, config, rows)
                    sidecar = {
                        **base,
                        "path": path.id,
                        "method": method,
                        "output_kind": _output_kind(method),
                        "request": {
                            **asdict(config),
                            "outputs": list(outputs),
                            **({"pair_separator": PAIR_SEPARATOR} if record.task == "text" else {}),
                        },
                        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                    if not ready:
                        sidecar["error"] = {
                            "stage": "start",
                            "message": json.dumps(obj.get("status"))[:2000],
                        }
                        _write(ws, path, record, sidecar, None)
                        results.append(sidecar)
                        continue
                    result = (
                        replay.replay_text(session, endpoint, X, config)  # pyright: ignore[reportArgumentType]
                        if record.task == "text"
                        else replay.replay(session, endpoint, X, config, request_outputs=outputs)  # pyright: ignore[reportArgumentType]
                    )
                    frame = pd.DataFrame(
                        {"row_id": row_ids, "ok": result.ok, "status": result.status}
                    )
                    for j in range(result.outputs.shape[1]):
                        frame[f"out_{j}"] = result.outputs[:, j]
                    sidecar["replay"] = result.summary()
                    _write(ws, path, record, sidecar, frame)
                    results.append(sidecar)
                    s = sidecar["replay"]
                    with _lock:
                        log(f"  {record.key} {path.id}: {s['rows_ok']}/{s['rows']} rows, "
                            f"p50 {s['latency_ms']['p50']} ms")  # fmt: skip
        if not ready:
            with _lock:
                log(f"  {record.key} {variant.name}: [red]not ready[/] "
                    f"{obj.get('status', {}).get('modelStatus', {})}")  # fmt: skip
    finally:
        if not keep:
            kubectl("delete", "inferenceservice", variant.name, "-n", namespace, "--wait=false",
                    check=False)  # fmt: skip
    return results


def run(
    ws: Workspace,
    records: Sequence[ModelRecord],
    namespace: str,
    kinds: Sequence[VariantName],
    batch_sizes: Sequence[int],
    rows: int | None,
    workers: int,
    keep: bool,
    log: Log,
) -> list[dict[str, Any]]:
    ws.init()
    store = ObjectStore.for_profile(namespace)
    gateway_ip = service_ip(*GATEWAY)
    uploads: dict[tuple[str, str], str] = {}
    tabular = [r for r in records if r.task == "tabular"]
    text = [r for r in records if r.task == "text"]
    # Staging writes files (LightGBM's export): do it once per model, before any thread runs.
    # Text models were staged where their MLflow artifacts live; here only checked.
    staged = {r.key: staging.stage(r, ws, RUNTIMES[r.runtime]) for r in tabular}
    staged |= {r.key: staging.load_staged(r, ws) for r in text}
    jobs = [(r, v) for r in tabular + text for v in variants_for(r, kinds)]
    log(f"{len(jobs)} InferenceServices in {namespace}, {workers} at a time; gateway {gateway_ip}")
    results: list[dict[str, Any]] = []

    def one(job: tuple[ModelRecord, Variant]) -> list[dict[str, Any]]:
        record, variant = job
        try:
            return serve_variant(ws, record, staged[record.key], variant, namespace, store,
                                 uploads, gateway_ip, batch_sizes, rows, keep, log)  # fmt: skip
        except Exception as e:  # one InferenceService failing must not stop the others
            with _lock:
                log(f"  {record.key} {variant.name}: [red]{type(e).__name__}: {e}[/]")
            return []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for out in pool.map(one, jobs):
            results.extend(out)
    return results
