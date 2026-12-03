"""The container harness: every golden set, through every container path, recorded per row.

For each model: stage it, then for each image (upstream, rock, rock-stable) and each method
the runtime offers (sklearnserver: ``predict`` and ``proba``; xgbserver and lgbserver:
``native``), start one container and replay the golden set once per request configuration
(REST to port 8080, gRPC to the server's gRPC port). A serving *path* is the combination
(paths.ServingPath), and its id names the directory its records go to:

    container.kserve.upstream.proba.grpc-fp64.native.b32

A build whose image is identical to one already replayed for the same model (lgbserver's two
rocks) is skipped and logged, not run twice.

    served/<path>/<dataset>/<model>.parquet   row_id, ok, status, out_0 .. out_k
    served/<path>/<dataset>/<model>.json      the path, image digest, container command,
                                              staging, replay summary and host environment

A server that fails to start (an artifact it cannot load, say) is recorded too: the sidecar
carries the error and the server's last log lines, and there is no parquet.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from parity import provenance
from parity.serving import container, replay, staging
from parity.serving.paths import ServingPath
from parity.serving.protocol import RequestConfig
from parity.serving.runtimes import (
    CPU_LIMIT,
    MEMORY_LIMIT,
    ImageSource,
    Method,
    runtime,
)
from parity.workspace import ModelRecord, Workspace

Log = Callable[[str], None]


__all__ = ["ServingPath", "run", "serve_model"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def image_cache_path(ws: Workspace, ref: str) -> Path:
    return ws.images_dir / (re.sub(r"[^\w.-]+", "_", ref) + ".json")


def describe_image(ws: Workspace, ref: str, refresh: bool = False) -> dict[str, Any]:
    """Image identity and contents, probed once and cached in the workspace."""
    path = image_cache_path(ws, ref)
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    info = container.image_info(ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2) + "\n")
    return info


def _write(
    ws: Workspace,
    path: ServingPath,
    record: ModelRecord,
    sidecar: dict[str, Any],
    frame: pd.DataFrame | None,
) -> None:
    out = ws.served_dir(path.id, record.dataset)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / f"{record.model}.parquet"
    if frame is not None:
        frame.to_parquet(stale, index=False)
    elif stale.exists():
        stale.unlink()
    (out / f"{record.model}.json").write_text(json.dumps(sidecar, indent=2, default=str) + "\n")


def serve_model(
    ws: Workspace,
    record: ModelRecord,
    sources: Sequence[ImageSource],
    methods: Sequence[Method] | None,
    configs: Sequence[RequestConfig],
    pull: bool,
    log: Log,
    rows: int | None = None,
) -> list[dict[str, Any]]:
    rt = runtime(record.runtime)
    staged = staging.stage(record, ws, rt)
    row_ids, X = staging.golden_matrix(record, ws)
    if rows is not None:  # a prefix of the golden set, for slow sweeps (batch size 1)
        row_ids, X = row_ids[:rows], X[:rows]
    model_name = f"{record.dataset}-{record.model}"
    host = provenance.environment()
    session = requests.Session()
    results: list[dict[str, Any]] = []

    replayed: dict[str, str] = {}
    for source in sources:
        if source not in rt.images:
            continue
        image = rt.images[source]
        if image in replayed:
            log(f"  {source}: same image as {replayed[image]}, skipped")
            continue
        replayed[image] = source
        container.ensure_image(image, pull)
        info = describe_image(ws, image)
        for method in rt.methods:
            if methods and method not in methods:
                continue
            server = container.ServerContainer(
                image=image,
                args=rt.args(model_name, method),
                env=rt.env(method),
                model_dir=Path(staged.path),
                grpc_port_in=rt.grpc_port,
            )
            base = {
                "record": record.model_dump(mode="json"),
                "runtime": rt.name,
                "image": {
                    "source": source,
                    "ref": image,
                    "digest": container.digest_of(info),
                    "id": info.get("id"),
                },
                "method": method,
                "output_kind": rt.output_kind(method),
                "staged": staged.as_dict(),
                "container": {
                    "docker": ["docker", *server.run_args()],
                    "cpus": CPU_LIMIT,
                    "memory": MEMORY_LIMIT,
                    "user": info.get("user"),
                },
                "host": host,
            }
            with server:
                try:
                    ready_s = server.wait_ready(model_name)
                    start_error = None
                except container.ServerFailedError as e:
                    ready_s, start_error = None, e
                for config in configs:
                    path = ServingPath("container", "kserve", source, method, config, rows)
                    sidecar = {**base, "path": path.id, "request": asdict(config)}
                    sidecar["container"] = {**base["container"], "ready_s": ready_s}
                    sidecar["recorded_at"] = _now()
                    if start_error is not None:
                        sidecar["error"] = {"stage": "start", "message": str(start_error)}
                        _write(ws, path, record, sidecar, None)
                        results.append(sidecar)
                        log(f"  {path.id}: [red]server failed to start[/]")
                        continue
                    endpoint = replay.Endpoint(
                        server.base_url, model_name, grpc_target=server.grpc_target
                    )
                    result = replay.replay(session, endpoint, X, config)
                    frame = pd.DataFrame(
                        {"row_id": row_ids, "ok": result.ok, "status": result.status}
                    )
                    for j in range(result.outputs.shape[1]):
                        frame[f"out_{j}"] = result.outputs[:, j]
                    sidecar["replay"] = result.summary()
                    _write(ws, path, record, sidecar, frame)
                    results.append(sidecar)
                    s = sidecar["replay"]
                    note = "" if s["rows_ok"] == s["rows"] else f" [yellow]{s['failed_batches']}[/]"
                    log(
                        f"  {path.id}: {s['rows_ok']}/{s['rows']} rows, "
                        f"p50 {s['latency_ms']['p50']} ms{note}"
                    )
    return results


def run(
    ws: Workspace,
    records: Sequence[ModelRecord],
    sources: Sequence[ImageSource],
    methods: Sequence[Method] | None,
    configs: Sequence[RequestConfig],
    pull: bool,
    log: Log,
    rows: int | None = None,
) -> list[dict[str, Any]]:
    ws.init()
    results: list[dict[str, Any]] = []
    for record in records:
        if record.task != "tabular":
            continue
        log(f"[bold]{record.key}[/] ({record.runtime})")
        results.extend(serve_model(ws, record, sources, methods, configs, pull, log, rows))
    return results
