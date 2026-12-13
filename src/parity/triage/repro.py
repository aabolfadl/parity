"""The smallest reproduction of a triaged run: one model, one row, one request.

``parity repro`` reads a run's triage (the walk keeps every row's value at every step), picks
the row the divergence moves most, and writes a directory someone else can run with nothing
but Docker and curl:

    model/          the files the server loaded, as it saw them at /mnt/models
    request.json    that row alone, encoded exactly as the run encoded it
    batch.json      the whole request the row travelled in, for an effect a single row hides
    expected.json   the row's reference value, the value the run served, and the cause
    repro.sh        starts the image the run was served from (pinned by digest) with the
                    runtime's arguments and environment, sends the request, prints the answer

With ``check=True`` the server is started here, through the same harness ``parity serve``
uses, and the answer is compared bit for bit with the value the run recorded for that row.
When one row does not reproduce it, the batch is tried, and ``repro.sh`` sends whichever does.

KServe's own runtimes over REST only: gRPC needs a client, and an MLServer runtime is started
by a ServingRuntime that a container run does not have.
"""

from __future__ import annotations

import json
import shlex
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from parity.compare import served_values
from parity.serving import protocol
from parity.serving.container import ServerContainer, ensure_image
from parity.serving.paths import ServingPath
from parity.serving.runtimes import HTTP_PORT, runtime
from parity.serving.staging import golden_matrix, load_staged
from parity.thresholds import POLICIES, decide
from parity.triage.walk import STEPS, _before, _positive, plan_for
from parity.workspace import Workspace

__all__ = ["ReproError", "make", "pick_row"]


class ReproError(RuntimeError):
    pass


def _same(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bitwise equality, with NaN (a failed row) equal to NaN."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b))


def pick_row(
    walk: pd.DataFrame,
    cause: str | None,
    label: bool,
    thresholds: dict[str, float],
    missing: np.ndarray | None = None,
) -> int:
    """The position (in the order sent) of the row that best shows the divergence.

    Only rows the deployment serves differently from the reference qualify. Among them: a row
    whose decision flips beats one that only moves; a row the cause step moves beats one it
    does not; then the largest difference, with a failed row (NaN) counted as the largest;
    then a row with a missing value of its own (``missing``), which a request of that row
    alone still carries, over one that only failed with the rest of its batch.
    """
    ref = walk["reference"].to_numpy(dtype=np.float64)
    served = walk["deployment"].to_numpy(dtype=np.float64)
    changed = ~_same(served, ref)
    if not changed.any():
        raise ReproError("the deployment serves every row as the reference does: nothing to show")
    failed = np.isnan(served) & ~np.isnan(ref)
    if label:
        flipped = changed
    else:
        flipped = np.zeros(len(walk), dtype=bool)
        ok = ~np.isnan(served)
        for p in POLICIES:
            flipped[ok] |= decide(served[ok], thresholds[p]) != decide(ref[ok], thresholds[p])
        flipped |= failed
    moved = np.zeros(len(walk), dtype=bool)
    if cause is not None and cause in walk.columns:
        steps = {s: True for s in STEPS if s in walk.columns}
        before = _before(cause, steps)
        if before != cause:
            moved = ~_same(walk[cause].to_numpy(), walk[before].to_numpy())
    size = np.where(failed, np.inf, np.abs(np.nan_to_num(served - ref)))
    # lexsort sorts by the last key first; negate to put the best row first.
    own = np.zeros(len(walk), dtype=bool) if missing is None else np.asarray(missing, dtype=bool)
    keys = (-own.astype(int), -size, -moved.astype(int), -flipped.astype(int), -changed.astype(int))
    order = np.lexsort(keys)
    return int(order[0])


def _pinned(image: dict[str, Any]) -> str:
    """A reference anyone can pull: the repository at the digest the run used."""
    ref = str(image.get("ref") or "")
    if "@" in ref:
        return ref.removeprefix("index.")
    digest = image.get("digest")
    if not digest:
        return ref
    tail = ref.rsplit("/", 1)[-1]
    repo = ref.rsplit(":", 1)[0] if ":" in tail else ref
    return f"{repo}@{digest}"


def _local_image(sidecar: dict[str, Any]) -> str:
    """What to start here: the local image id a container run recorded, else the digest."""
    image = sidecar.get("image") or {}
    if not sidecar.get("isvc") and image.get("id"):
        return str(image["id"])
    return _pinned(image)


def _copy_model(files: list[str], source: Path, target: Path) -> None:
    for name in files:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, dest)


def _script(
    *,
    image: str,
    args: list[str],
    env: dict[str, str],
    url: str,
    ready: str,
    body: str,
    note: list[str],
) -> str:
    env_flags = " ".join(f"-e {shlex.quote(f'{k}={v}')}" for k, v in sorted(env.items()))
    lines = [
        "#!/usr/bin/env bash",
        *(f"# {line}" for line in note),
        "set -euo pipefail",
        'cd "$(dirname "$0")"',
        f"IMAGE=${{IMAGE:-{image}}}",
        "PORT=${PORT:-18080}",
        f"BODY=${{BODY:-{body}}}",
        'NAME="parity-repro-$$"',
        f'docker run -d --rm --name "$NAME" -p "127.0.0.1:$PORT:{HTTP_PORT}" \\',
        "  --cpus 1 --memory 2g --cap-drop ALL --security-opt no-new-privileges \\",
        f'  {env_flags + " " if env_flags else ""}-v "$PWD/model:/mnt/models:ro" "$IMAGE" \\',
        f"  {' '.join(shlex.quote(a) for a in args)} >/dev/null",
        "trap 'docker rm -f \"$NAME\" >/dev/null' EXIT",
        f'until curl -sf "localhost:$PORT{ready}" >/dev/null; do sleep 1; done',
        'curl -s -H "content-type: application/json" \\',
        f'  "localhost:$PORT{url}" --data-binary "@$BODY"',
        "echo",
    ]
    return "\n".join(lines) + "\n"


def _send(server: ServerContainer, url: str, body: bytes) -> tuple[int, bytes]:
    response = requests.post(
        f"{server.base_url}{url}",
        data=body,
        headers={"content-type": "application/json"},
        timeout=120,
    )
    return response.status_code, response.content


def make(
    ws: Workspace,
    path_id: str,
    dataset: str,
    model: str,
    out: Path,
    *,
    row_id: int | None = None,
    check: bool = False,
    pull: bool = False,
) -> dict[str, Any]:
    """Write the reproduction of one triaged run to ``out``; return what ``expected.json`` holds
    (plus the check, when asked for)."""
    path = ServingPath.parse(path_id)
    if path.server != "kserve":
        raise ReproError(f"{path.server}: only KServe's own runtimes are supported")
    if path.request.protocol == "grpc":
        raise ReproError("gRPC paths need a client; only REST paths are supported")
    served_json = ws.served_dir(path_id, dataset) / f"{model}.json"
    triage_dir = ws.root / "triage" / path_id / dataset
    if not served_json.exists():
        raise ReproError(f"no served run at {served_json}")
    if not (triage_dir / f"{model}.parquet").exists():
        raise ReproError(f"run `parity triage --path {path_id}` first: no walk in {triage_dir}")
    sidecar = json.loads(served_json.read_text())
    triaged = json.loads((triage_dir / f"{model}.json").read_text())
    walk = pd.read_parquet(triage_dir / f"{model}.parquet")
    if "deployment" not in walk.columns:
        # A walk stops at the step that fails; what was served is in the run's own record.
        served_frame = pd.read_parquet(served_json.with_suffix(".parquet")).set_index("row_id")
        aligned = served_frame.loc[walk["row_id"]].reset_index()
        walk = walk.assign(deployment=served_values(sidecar, aligned))
    rec = sidecar["record"]
    record = ws.read_index()[f"{rec['dataset']}/{rec['model']}"]
    if record.task != "tabular":
        raise ReproError("text runs are not supported yet")
    label = sidecar["output_kind"] == "label"
    plan = plan_for(sidecar, path, record, ws)
    positive = load_staged(record, ws).positive_index

    row_ids, X_all = golden_matrix(record, ws)
    X = X_all[pd.Index(row_ids).get_indexer(walk["row_id"])]
    if row_id is None:
        missing = np.asarray(np.isnan(X).any(axis=1))
        pos = pick_row(walk, triaged.get("cause"), label, rec["thresholds"], missing)
    else:
        hits = np.flatnonzero(walk["row_id"].to_numpy() == row_id)
        if not len(hits):
            raise ReproError(f"row {row_id} was not in this run")
        pos = int(hits[0])
    chosen = int(walk["row_id"].iloc[pos])
    batch = path.request.batch_size
    first = pos - pos % batch
    single = replace(path.request, batch_size=1)
    one = protocol.encode(X[pos : pos + 1], single, plan.request_outputs)
    whole = protocol.encode(X[first : first + batch], path.request, plan.request_outputs)

    rt = runtime(sidecar["runtime"])
    model_name = (sidecar.get("isvc") or {}).get("name") or (plan.server or {})["model_name"]
    args = rt.args(model_name, sidecar["method"])
    env = rt.env(sidecar["method"])
    url = protocol.url_path(path.request.protocol, model_name)
    ready = f"/v2/models/{model_name}/ready"

    out.mkdir(parents=True, exist_ok=True)
    if (out / "model").exists():
        shutil.rmtree(out / "model")
    _copy_model(plan.files, plan.model_dir, out / "model")
    (out / "request.json").write_bytes(one + b"\n")
    (out / "batch.json").write_bytes(whole + b"\n")

    reference = float(walk["reference"].iloc[pos])
    served = float(walk["deployment"].iloc[pos])
    expected: dict[str, Any] = {
        "path": path_id,
        "dataset": dataset,
        "model": model,
        "row_id": chosen,
        "row_in_batch": pos - first,
        "features": [None if np.isnan(v) else float(v) for v in X[pos]],
        "output": "label" if label else ("P(positive)" if positive >= 0 else "score"),
        "reference": None if np.isnan(reference) else reference,
        "served": None if np.isnan(served) else served,
        "cause": triaged.get("cause"),
        "cause_text": triaged.get("cause_text"),
        "image": _pinned(sidecar.get("image") or {}),
        "deployment": "InferenceService" if sidecar.get("isvc") else "container",
    }

    body = "request.json"
    if check:
        expected["check"] = result = _check(
            image=_local_image(sidecar),
            args=args,
            env=env,
            model_dir=out / "model",
            model_name=model_name,
            url=url,
            one=one,
            whole=whole,
            pos_in_batch=pos - first,
            protocol_=path.request.protocol,
            plan=plan,
            positive=positive,
            served=served,
            pull=pull,
        )
        if not result["one_row"]["reproduces"] and result.get("batch", {}).get("reproduces"):
            body = "batch.json"
    expected["body"] = body

    note = [
        f"{path_id}  {dataset}/{model}  row {chosen}",
        f"cause: {triaged.get('cause_text') or triaged.get('cause')}",
        f"reference {expected['reference']!r}, served {expected['served']!r}"
        + (f" (row {pos - first} of {body})" if body == "batch.json" else ""),
    ]
    if sidecar.get("isvc"):
        note.append("The run was an InferenceService; this starts the same image in Docker.")
    script = _script(
        image=expected["image"], args=args, env=env, url=url, ready=ready, body=body, note=note
    )
    (out / "repro.sh").write_text(script)
    (out / "repro.sh").chmod(0o755)
    (out / "expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    return expected


def _value(
    status: int, content: bytes, protocol_: Any, n_rows: int, row: int, plan: Any, positive: int
) -> tuple[float, str | None]:
    if status != 200:
        return float("nan"), f"HTTP {status}: {content[:300].decode(errors='replace')}"
    decoded = protocol.decode(content, protocol_, n_rows)
    return float(_positive(decoded.values, plan, positive)[row]), None


def _check(
    *,
    image: str,
    args: list[str],
    env: dict[str, str],
    model_dir: Path,
    model_name: str,
    url: str,
    one: bytes,
    whole: bytes,
    pos_in_batch: int,
    protocol_: Any,
    plan: Any,
    positive: int,
    served: float,
    pull: bool,
) -> dict[str, Any]:
    ensure_image(image, pull)
    n_whole = len(json.loads(whole).get("instances") or []) or None
    with ServerContainer(image=image, args=args, env=env, model_dir=model_dir) as server:
        server.wait_ready(model_name)
        result: dict[str, Any] = {}
        status, content = _send(server, url, one)
        value, error = _value(status, content, protocol_, 1, 0, plan, positive)
        result["one_row"] = {
            "value": None if np.isnan(value) else value,
            "error": error,
            "reproduces": bool(_same(np.array([value]), np.array([served]))[0]),
        }
        if not result["one_row"]["reproduces"]:
            if n_whole is None:  # V2: the shape is in the body
                n_whole = json.loads(whole)["inputs"][0]["shape"][0]
            status, content = _send(server, url, whole)
            value, error = _value(status, content, protocol_, n_whole, pos_in_batch, plan, positive)
            result["batch"] = {
                "value": None if np.isnan(value) else value,
                "error": error,
                "reproduces": bool(_same(np.array([value]), np.array([served]))[0]),
            }
    return result
