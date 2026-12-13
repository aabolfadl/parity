"""RQ2: walk from the reference to the served answer one stage at a time.

For a served run (one model on one serving path), triage recomputes the answer at every stage
between the validated model and the server's response, changing one thing per step:

  reference    the recorded reference: the reference environment, float64 rows, one call, the
               deterministic settings (a forest single-threaded)
  machine      the reference procedure (MLflow's native loader) on the machine triage runs on:
               zero by construction where the reference was built, a CPU effect on a cluster node
  format       the file the runtime loads (the pickle, or the exported booster), in the reference
               environment
  batch        the served batch size
  threads      the model's as-logged thread settings (a forest's pickled ``n_jobs``)
  transport    the rows the server actually hands the model: each request body as sent, decoded
               by the server's own decoder *inside the serving image*, then scored in the
               reference environment
  environment  the same decoded rows scored inside the serving image: its library versions, its
               BLAS, its CPU quota
  server       the runtime's own model class, in process inside the image, on the request bodies
               (method selection, output assembly; everything but HTTP)
  deployment   what was served over HTTP (container, pod, Knative, Istio, the node's CPU)

Each step is compared bit for bit with the step before it. A step that moves scores is a
contributor; the step that flips decisions at an operating point is the root cause. Two
single-change checks confirm the attribution the way the design asks ("change one stage at a
time"): ``transport alone`` (the decoded rows, reference settings, reference environment) and
``environment alone`` (the reference's float64 rows in one call, inside the image).

If the server step equals the served answer bit for bit, the walk explains the whole difference
and the HTTP layer contributes nothing. A forest is the one model whose scores move without a
cause (thread scheduling), so its steps are judged against its measured noise floor.

The configuration a path declares (sklearnserver's default ``predict()``, an FP32 tensor, a NaN
token) is known before triage starts; the walk shows *where* it acts. A label path is walked in
labels (``predict()`` throughout) and compared with the reference's ``predict``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from parity import numerics
from parity.compare import classify, served_values
from parity.reference import REFERENCE_OVERRIDES
from parity.serving import protocol
from parity.serving.paths import ServingPath
from parity.serving.staging import golden_matrix, load_staged
from parity.thresholds import POLICIES, decide
from parity.triage.executors import Executor, HostExecutor, Request, RunnerResult
from parity.workspace import ModelRecord, Workspace

STEPS: tuple[str, ...] = (
    "machine",
    "format",
    "batch",
    "threads",
    "transport",
    "environment",
    "server",
    "deployment",
)
CHECKS = ("transport alone", "environment alone")
_NOISY = ("threads", "transport", "environment", "server", "deployment")

# What each step changes, for reports.
CAUSES = {
    "machine": "the CPU (kernels chosen for the instruction set)",
    "format": "format conversion (the file the runtime loads)",
    "batch": "batch size (the model library's numerics)",
    "threads": "thread scheduling (nondeterministic summation)",
    "transport": "transport (the rows the server's decoder builds)",
    "environment": "library versions in the serving image",
    "server": "the runtime's model code (method, output assembly)",
    "deployment": "deployment (HTTP, pod, node)",
}


@dataclass
class Step:
    name: str
    values: NDArray[np.float64] | None
    error: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Plan:
    """How one runtime loads and calls a model, in plain form and as its own model class."""

    plain: dict[str, Any]  # load op for the model file with the model library alone
    server: dict[str, Any] | None  # load op for the runtime's model class
    server_kind: str  # kserve | mlserver
    method: str  # score method for the plain model: proba | predict | native
    serve_env: dict[str, str]
    serve_output: str | None  # MLServer: the named output a request asked for
    request_outputs: tuple[str, ...]  # what the request bodies ask for (V2 named outputs)
    model_dir: Path
    files: list[str]
    artifact_dir: Path  # the MLflow artifact the reference was loaded from
    flavor: str


def _files(directory: Path) -> list[str]:
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())


def plan_for(
    sidecar: dict[str, Any], path: ServingPath, record: ModelRecord, ws: Workspace
) -> Plan:
    staged = load_staged(record, ws)
    label = sidecar["output_kind"] == "label"
    flavor = record.flavor
    model_name = sidecar.get("model_name") or f"{record.dataset}-{record.model}"
    if path.server == "mlserver-mlflow":
        directory = Path(record.artifact_location.removeprefix("file://"))
        return Plan(
            plain={"loader": "mlflow-pyfunc"},
            server={"loader": "mlserver-mlflow", "model_name": model_name, "file": None},
            server_kind="mlserver",
            method="predict",
            serve_env={},
            serve_output=None,
            request_outputs=(),
            model_dir=directory,
            files=_files(directory),
            artifact_dir=directory,
            flavor="pyfunc",
        )
    artifact = Path(record.artifact_location.removeprefix("file://"))
    directory = Path(staged.path)
    model_file = staged.model_file
    # The whole directory, as the server saw it at /mnt/models (MLmodel and all).
    files = _files(directory)
    if flavor == "sklearn":
        plain: dict[str, Any] = {"loader": "pickle", "file": model_file}
        method = "predict" if label else "proba"
    elif flavor == "xgboost":
        plain = {"loader": "xgb-booster", "file": model_file, "overrides": {"nthread": 1}}
        method = "predict" if label else "native"  # MLServer's predict returns labels
    else:
        plain = {"loader": "lgb-booster", "file": model_file, "overrides": {"num_threads": 1}}
        method = "predict" if label else "native"
    if path.server == "mlserver":
        loader = {
            "sklearn": "mlserver-sklearn",
            "xgboost": "mlserver-xgboost",
            "lightgbm": "mlserver-lightgbm",
        }[flavor]
        outputs = ("predict_proba",) if path.method == "proba" else ()
        return Plan(
            plain=plain,
            server={"loader": loader, "model_name": model_name, "file": None},
            server_kind="mlserver",
            method=method,
            serve_env={},
            serve_output=outputs[0] if outputs else None,
            request_outputs=outputs,
            model_dir=directory,
            files=files,
            artifact_dir=artifact,
            flavor=flavor,
        )
    loader = {"sklearn": "kserve-sklearn", "xgboost": "kserve-xgb", "lightgbm": "kserve-lgb"}[
        flavor
    ]
    return Plan(
        plain=plain,
        server={"loader": loader, "model_name": model_name, "nthread": 1},
        server_kind="kserve",
        method=method,
        serve_env={"PREDICT_PROBA": "true"} if path.method == "proba" else {},
        serve_output=None,
        request_outputs=(),
        model_dir=directory,
        files=files,
        artifact_dir=artifact,
        flavor=flavor,
    )


def request_bodies(
    X: NDArray[np.float64],
    config: protocol.RequestConfig,
    model_name: str,
    outputs: tuple[str, ...],
) -> list[bytes]:
    """The bodies the harness sent, rebuilt with the same encoder and batching."""
    bodies = []
    for i in range(0, len(X), config.batch_size):
        chunk = X[i : i + config.batch_size]
        if config.protocol == "grpc":
            bodies.append(protocol.encode_grpc(chunk, config, model_name).SerializeToString())
        else:
            bodies.append(protocol.encode(chunk, config, outputs=outputs))
    return bodies


def _positive(values: NDArray[Any], plan: Plan, positive: int) -> NDArray[np.float64]:
    """A server step's output as one value per row: P(positive), a native score or a label."""
    v = np.asarray(values)
    if v.ndim == 2 and v.shape[1] > 1:
        v = v[:, positive]
    return v.reshape(len(v), -1)[:, 0].astype(np.float64)


@dataclass
class Walk:
    """Everything one triage produced; ``record`` is what gets written and tabulated."""

    record: dict[str, Any]
    frame: pd.DataFrame


def _compare(a: NDArray[np.float64], b: NDArray[np.float64], dtype: str) -> dict[str, Any]:
    equal = a.view(np.uint64) == b.view(np.uint64)
    out: dict[str, Any] = {"rows_changed": int((~equal).sum())}
    if out["rows_changed"] and not np.isnan(a).any() and not np.isnan(b).any():
        if dtype == "float32":
            out["max_ulp"] = int(
                numerics.ulp_distance(a.astype(np.float32), b.astype(np.float32)).max()
            )
        else:
            out["max_ulp"] = int(numerics.ulp_distance(a, b).max())
        out["max_abs"] = float(np.abs(a - b).max())
    else:
        out["max_ulp"] = 0
        out["max_abs"] = 0.0
    return out


def _flips(
    values: NDArray[np.float64],
    reference: NDArray[np.float64],
    thresholds: dict[str, float],
    label: bool,
) -> dict[str, int]:
    if label:
        return {"labels": int((values != reference).sum())}
    return {
        p: int((decide(values, thresholds[p]) != decide(reference, thresholds[p])).sum())
        for p in POLICIES
    }


def run_walk(
    sidecar: dict[str, Any],
    frame: pd.DataFrame | None,
    ws: Workspace,
    image: Executor,
    host: Executor | None = None,
) -> Walk:
    host = host or HostExecutor()
    path = ServingPath.parse(sidecar["path"])
    rec = sidecar["record"]
    record = ws.read_index()[f"{rec['dataset']}/{rec['model']}"]
    plan = plan_for(sidecar, path, record, ws)
    label = sidecar["output_kind"] == "label"
    tier, factor = classify(path)

    # The rows the run covered, in the order they were sent.
    row_ids, X_all = golden_matrix(record, ws)
    if frame is not None:
        pos = pd.Index(row_ids).get_indexer(frame["row_id"])
        sent_ids = frame["row_id"].to_numpy()
    else:
        n = path.request.batch_size * 0 + (path.rows or len(row_ids))
        pos = np.arange(min(n, len(row_ids)))
        sent_ids = row_ids[pos]
    X = X_all[pos]
    ref_frame = pd.read_parquet(ws.reference_dir(record.dataset) / f"{record.model}.parquet")
    ref_meta = json.loads((ws.reference_dir(record.dataset) / f"{record.model}.json").read_text())
    ref_frame = ref_frame.set_index("row_id").loc[sent_ids]
    reference = ref_frame["predict" if label else "score"].to_numpy(dtype=np.float64)
    dtype = "float32" if ref_meta.get("score_dtype") == "float32" else "float64"
    floor = int((ref_meta.get("threading_noise") or {}).get("max_ulp") or 0)
    thresholds: dict[str, float] = rec["thresholds"]
    staged = load_staged(record, ws) if path.server != "mlserver-mlflow" else None
    positive = staged.positive_index if staged else 1
    model_name = plan.server["model_name"] if plan.server else "m"
    bodies = request_bodies(X, path.request, model_name, plan.request_outputs)
    batch = path.request.batch_size
    overrides = REFERENCE_OVERRIDES.get(record.model, {})
    plain_ref = {**plan.plain, "overrides": {**plan.plain.get("overrides", {}), **overrides}}

    # --- in the serving image: decode, environment, server, environment alone
    img = Request()
    img.add_model_dir(plan.model_dir, plan.files)
    names = [img.add_bytes(f"body/{i}", b) for i, b in enumerate(bodies)]
    # Each body's row count: a body the server refuses fails that many rows, as it did when served.
    rows = [len(X[i : i + batch]) for i in range(0, len(X), batch)]
    img.add_array("X", X)
    img.op("env", id="env")
    img.op(
        "decode",
        id="decoded",
        server=plan.server_kind,
        protocol=path.request.protocol,
        bodies=names,
        rows=rows,
        model_name=model_name,
        return_parts=True,
    )
    img.op("load", id="plain", positive=positive, **plan.plain)
    img.op("load", id="plain_ref", positive=positive, **plain_ref)
    img.op("score", id="environment", model="plain", input="decoded", method=plan.method)
    img.op("score", id="environment alone", model="plain_ref", input="X", method=plan.method)
    if plan.server is not None:
        img.op("load", id="srv", positive=positive, **plan.server)
        img.op(
            "serve",
            id="server",
            model="srv",
            protocol=path.request.protocol,
            bodies=names,
            rows=rows,
            model_name=model_name,
            env=plan.serve_env,
            output=plan.serve_output,
        )
    in_image = image.run(img)

    # --- in the reference environment: format, batch, threads, transport, transport alone
    hst = Request()
    hst.add_model_dir(plan.model_dir, plan.files)
    if plan.flavor == "pyfunc":
        machine_load: dict[str, Any] = {"loader": "mlflow-pyfunc"}
    else:
        if plan.artifact_dir.resolve() == plan.model_dir.resolve():
            machine_dir = "model"
        else:
            machine_dir = "artifact"
            hst.add_model_dir(plan.artifact_dir, _files(plan.artifact_dir), dir_name="artifact")
        machine_load = {
            "loader": "mlflow-native",
            "flavor": plan.flavor,
            "dir": machine_dir,
            "overrides": overrides,
        }
    hst.add_array("X", X)
    hst.op("env", id="env")
    hst.op("load", id="mlflow", positive=positive, **machine_load)
    hst.op(
        "score",
        id="machine",
        model="mlflow",
        input="X",
        method="predict" if label or plan.flavor == "pyfunc" else "proba",
    )
    hst.op("load", id="plain_ref", positive=positive, **plain_ref)
    hst.op("load", id="plain", positive=positive, **plan.plain)
    hst.op("score", id="format", model="plain_ref", input="X", method=plan.method)
    hst.op("score", id="batch", model="plain_ref", input="X", method=plan.method, batch=batch)
    hst.op("score", id="threads", model="plain", input="X", method=plan.method, batch=batch)
    decoded = in_image.results.get("decoded") or {}
    parts = [f"decoded/{i}" for i in range(len(bodies))] if decoded.get("ok") else []
    refused = {f"decoded/{i}": rows[i] for i in decoded.get("failed", [])}
    for k in parts:
        if k not in refused:
            hst.add_array(k, in_image.arrays[k])
    if parts:
        for sid, model in (("transport", "plain"), ("transport alone", "plain_ref")):
            hst.op(
                "score", id=sid, model=model, input=parts, failed_rows=refused, method=plan.method
            )
    in_host = host.run(hst)

    def step(name: str, result: RunnerResult, convert: bool = False) -> Step:
        if name not in result.arrays:
            err = result.error(name)
            for dep in ("decoded", "plain", "plain_ref", "srv", "mlflow"):
                err = err or result.error(dep)
            if name.startswith("transport"):  # it scores what the image decoded
                err = err or in_image.error("decoded")
            return Step(name, None, err or "not computed")
        values = result.arrays[name]
        values = _positive(values, plan, positive) if convert else values.astype(np.float64)
        return Step(name, values)

    served: Step
    if frame is not None and not bool(frame["ok"].to_numpy(dtype=bool).any()):
        codes = sorted({int(c) for c in frame["status"]})
        served = Step("deployment", None, f"every request refused (HTTP {codes})")
    elif frame is not None:
        ok = frame["ok"].to_numpy(dtype=bool)
        sv = served_values(sidecar, frame)
        served = Step(
            "deployment", np.where(ok, sv, np.nan), detail={"rows_failed": int((~ok).sum())}
        )
    else:
        served = Step(
            "deployment",
            None,
            (sidecar.get("error") or {}).get("detail")
            or (sidecar.get("error") or {}).get("stage")
            or "failed",
        )

    steps = [
        step("machine", in_host),
        step("format", in_host),
        step("batch", in_host),
        step("threads", in_host),
        step("transport", in_host),
        step("environment", in_image),
        step("server", in_image, convert=True),
        served,
    ]
    checks = [step("transport alone", in_host), step("environment alone", in_image)]
    record_out = _attribute(steps, checks, reference, thresholds, label, dtype, floor, ref_meta)
    record_out.update(
        path=sidecar["path"],
        dataset=record.dataset,
        model=record.model,
        tier=tier,
        config_factor=factor,
        deployment=path.deployment,
        server=path.server,
        source=path.source,
        method=path.method,
        wire=path.request.wire,
        missing=path.request.missing,
        batch_size=batch,
        rows=len(sent_ids),
        output_kind=sidecar["output_kind"],
        image=(sidecar.get("image") or {}).get("ref") or (sidecar.get("pod") or {}).get("image"),
        executor=image.describe(),
        decoded=in_image.results.get("decoded"),
        env_image=in_image.results.get("env"),
        env_host=in_host.results.get("env"),
    )
    cols: dict[str, Any] = {"row_id": sent_ids, "reference": reference}
    for s in [*steps, *checks]:
        if s.values is not None:
            cols[s.name.replace(" ", "_")] = s.values
    return Walk(record_out, pd.DataFrame(cols))


def _attribute(
    steps: list[Step],
    checks: list[Step],
    reference: NDArray[np.float64],
    thresholds: dict[str, float],
    label: bool,
    dtype: str,
    floor: int,
    ref_meta: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {"steps": {}, "checks": {}}
    prev = reference
    prev_flips = _flips(reference, reference, thresholds, label)
    contributors: list[str] = []
    failed_at: str | None = None
    jittered = False
    for s in steps:
        if s.values is None:
            out["steps"][s.name] = {"error": s.error}
            failed_at = failed_at or s.name
            break
        values = s.values
        ok = ~np.isnan(values)
        prev_ok = ~np.isnan(prev)
        both = ok & prev_ok
        cmp = _compare(values[both], prev[both], dtype)
        # Rows that start or stop failing at this step (a body the server refuses).
        failed_changed = int((ok != prev_ok).sum())
        flips = _flips(values[ok], reference[ok], thresholds, label)
        # A forest's thread scheduling moves a few rows by a few ULP at every multi-threaded
        # step from ``threads`` on. The floor bounds one jittered result's distance from the
        # deterministic reference, so two jittered results may be twice that apart. Within it,
        # and with no new flip, that's noise.
        allowed = floor * (2 if jittered else 1)
        noise = (
            s.name in _NOISY
            and floor > 0
            and cmp["max_ulp"] <= allowed
            and sum(flips.values()) == sum(prev_flips.values())
        )
        jittered = jittered or (s.name in _NOISY and floor > 0)
        out["steps"][s.name] = {
            **cmp,
            "flips": flips,
            "noise": bool(noise),
            "rows_failed": int((~ok).sum()),
            "rows_failed_changed": failed_changed,
        }
        if int((~ok).sum()):
            failed_at = failed_at or s.name
        if (cmp["rows_changed"] and not noise) or failed_changed:
            contributors.append(s.name)
        prev, prev_flips = values, flips
    for c in checks:
        if c.values is None:
            out["checks"][c.name] = {"error": c.error}
            continue
        served = steps[-1].values
        same = None
        if served is not None:
            ok = ~np.isnan(served)
            same = _compare(c.values[ok], served[ok], dtype)["rows_changed"] == 0
        out["checks"][c.name] = {
            **_compare(c.values, reference, dtype),
            "flips": _flips(c.values, reference, thresholds, label),
            "reproduces_served": same,
        }
    # The root cause: the step whose change flips decisions (else moves the most rows); a step
    # that failed outright (a model that won't load, a body the decoder refuses) is the cause.
    if failed_at:
        cause = failed_at
    else:
        flipping = [
            n
            for n in contributors
            if sum(out["steps"][n]["flips"].values())
            != sum(out["steps"][_before(n, out["steps"])]["flips"].values())
        ]
        if flipping:
            cause = flipping[0]
        elif contributors:
            cause = max(contributors, key=lambda n: out["steps"][n]["rows_changed"])
        else:
            cause = None
    server = out["steps"].get("server", {})
    deployment = out["steps"].get("deployment", {})
    # A run every request of which failed is explained when the walk fails the same way first.
    last = steps[-1].values
    served_failed = last is None or bool(np.isnan(last).all())
    out.update(
        contributors=contributors,
        cause=cause,
        cause_text=CAUSES.get(cause or "", "none: every step agrees with the reference"),
        failed_at=failed_at,
        explained_in_process=bool(failed_at and served_failed)
        or (
            "rows_changed" in deployment
            and (deployment["rows_changed"] == 0 or deployment.get("noise", False))
            and deployment.get("rows_failed_changed", 0) == 0
            and "error" not in server
        ),
        noise_floor_ulp=floor,
    )
    return out


def _before(name: str, steps: dict[str, Any]) -> str:
    order = [n for n in STEPS if n in steps]
    i = order.index(name)
    return order[i - 1] if i else name


def write(ws: Workspace, walk: Walk) -> Path:
    rec = walk.record
    out = ws.root / "triage" / rec["path"] / rec["dataset"]
    out.mkdir(parents=True, exist_ok=True)
    walk.frame.to_parquet(out / f"{rec['model']}.parquet", index=False)
    target = out / f"{rec['model']}.json"
    target.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    return target
