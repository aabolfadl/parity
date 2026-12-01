"""The container harness: every golden set, through every container path, recorded per row.

For each model: stage it, then for each image (upstream, rock) and each method the runtime
offers (sklearnserver: ``predict`` and ``proba``; xgbserver and lgbserver: ``native``), start
one container and replay the golden set once per request configuration. A serving *path* is
the combination, and its id names the directory its records go to:

    <source>.<method>.<wire>.<missing>.b<batch>     e.g. upstream.proba.v2-fp32.null.b32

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
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from parity import provenance
from parity.serving import container, replay, staging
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


@dataclass(frozen=True)
class ServingPath:
    source: ImageSource
    method: Method
    request: RequestConfig

    @property
    def id(self) -> str:
        return f"{self.source}.{self.method}.{self.request.id}"

    @classmethod
    def parse(cls, path_id: str) -> ServingPath:
        m = re.fullmatch(
            r"(upstream|rock)\.(predict|proba|native)\.([\w-]+)\.(null|nan)\.b(\d+)", path_id
        )
        if m is None:
            raise ValueError(f"not a serving path id: {path_id!r}")
        source, method, wire, missing, batch = m.groups()
        return cls(source, method, RequestConfig.parse(wire, missing, int(batch)))  # pyright: ignore[reportArgumentType]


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
) -> list[dict[str, Any]]:
    rt = runtime(record.runtime)
    staged = staging.stage(record, ws, rt)
    row_ids, X = staging.golden_matrix(record, ws)
    model_name = f"{record.dataset}-{record.model}"
    host = provenance.environment()
    session = requests.Session()
    results: list[dict[str, Any]] = []

    for source in sources:
        image = rt.images[source]
        container.ensure_image(image, pull)
        info = describe_image(ws, image)
        for method in rt.methods:
            if methods and method not in methods:
                continue
            server = container.ServerContainer(
                image=image,
                args=rt.args(model_name),
                env=rt.env(method),
                model_dir=Path(staged.path),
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
                    path = ServingPath(source, method, config)
                    sidecar = {**base, "path": path.id, "request": asdict(config)}
                    sidecar["container"] = {**base["container"], "ready_s": ready_s}
                    sidecar["recorded_at"] = _now()
                    if start_error is not None:
                        sidecar["error"] = {"stage": "start", "message": str(start_error)}
                        _write(ws, path, record, sidecar, None)
                        results.append(sidecar)
                        log(f"  {path.id}: [red]server failed to start[/]")
                        continue
                    result = replay.replay(
                        session, replay.Endpoint(server.base_url, model_name), X, config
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
) -> list[dict[str, Any]]:
    ws.init()
    results: list[dict[str, Any]] = []
    for record in records:
        if record.task != "tabular":
            continue
        log(f"[bold]{record.key}[/] ({record.runtime})")
        results.extend(serve_model(ws, record, sources, methods, configs, pull, log))
    return results
