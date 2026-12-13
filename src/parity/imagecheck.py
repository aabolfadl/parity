"""Check a model-server image against the corpus before it ships: the gate, once per model.

A new image (a KServe release, a rebuilt rock) is a new environment for every model users have
already validated. ``check_image`` serves each corpus model the image's runtime handles in a
container started the way Charmed Kubeflow's ServingRuntime starts the pod (the charm's
arguments, 1 CPU, 2 GiB, a non-root user), with scores requested (``PREDICT_PROBA`` for
sklearnserver), replays the model's gate bundle and keeps the gate's report. An image passes when
every model makes the validated decision on every golden row at every operating point.

This is the check a rock's CI could run on each build, and the one run here on KServe
v0.22.0-rc1 before Charmed Kubeflow moves to it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from parity import bundles, gate
from parity.serving import container, staging
from parity.serving.runtimes import RUNTIMES, Method, Runtime
from parity.workspace import ModelRecord, Workspace

Log = Callable[[str], None]


@dataclass
class ModelCheck:
    key: str
    image: str
    report: gate.Report | None  # None: the server never became ready
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.report is not None and self.report.passed

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "image": self.image,
            "passed": self.passed,
            "error": self.error,
            "report": None if self.report is None else self.report.to_dict(),
        }


def runtime_for(image: str, name: str | None = None) -> Runtime:
    """The runtime named, or the one whose name the image reference contains."""
    if name is not None:
        return RUNTIMES[name]
    repo = image.rsplit("/", 1)[-1].split(":")[0].split("@")[0]
    matches = [rt for rt in RUNTIMES.values() if repo.startswith(rt.name)]
    if len(matches) != 1:
        raise ValueError(f"can't tell the runtime of {image!r}; pass it by name")
    return matches[0]


def score_method(rt: Runtime) -> Method:
    """The method that returns scores, as a team that thresholds them would deploy it."""
    return "proba" if "proba" in rt.methods else "native"


def models_for(ws: Workspace, rt: Runtime, keys: Iterable[str] | None = None) -> list[ModelRecord]:
    wanted = set(keys) if keys is not None else None
    return [
        r
        for r in ws.read_index().values()
        if r.task == "tabular" and r.runtime == rt.name and (wanted is None or r.key in wanted)
    ]


def check_model(
    ws: Workspace,
    record: ModelRecord,
    image: str,
    rt: Runtime,
    *,
    wire: str | None = None,
    batch_size: int = 32,
    tolerance: gate.Tolerance | None = None,
) -> ModelCheck:
    staged = staging.stage(record, ws, rt)
    bundle = bundles.bundle_for(ws, record)
    name = f"{record.dataset}-{record.model}"
    method = score_method(rt)
    server = container.ServerContainer(
        image=image,
        args=rt.args(name, method),
        env=rt.env(method),
        model_dir=Path(staged.path),
        grpc_port_in=rt.grpc_port,
    )
    with server:
        try:
            server.wait_ready(name)
        except container.ServerFailedError as e:
            return ModelCheck(record.key, image, None, _last_line(str(e)))
        report = gate.check(
            bundle,
            server.base_url,
            name,
            wire=wire,
            batch_size=batch_size,
            tolerance=tolerance or gate.Tolerance(),
        )
    report.meta = {**bundle.meta, "image": image, "method": method}
    return ModelCheck(record.key, image, report, report.first_error)


def check_image(
    ws: Workspace,
    image: str,
    *,
    runtime_name: str | None = None,
    keys: Iterable[str] | None = None,
    wire: str | None = None,
    batch_size: int = 32,
    pull: bool = False,
    tolerance: gate.Tolerance | None = None,
    log: Log = print,
) -> list[ModelCheck]:
    rt = runtime_for(image, runtime_name)
    container.ensure_image(image, pull)
    out = []
    for record in models_for(ws, rt, keys):
        check = check_model(
            ws, record, image, rt, wire=wire, batch_size=batch_size, tolerance=tolerance
        )
        log(f"{record.key}: {_verdict(check)}")
        out.append(check)
    return out


def _last_line(text: str) -> str:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1][:300] if lines else text[:300]


def _verdict(check: ModelCheck) -> str:
    if check.report is None:
        return f"FAIL (never ready: {check.error})"
    r = check.report
    flips = " / ".join(str(p.flips) for p in r.operating_points.values())
    return f"{'PASS' if r.passed else 'FAIL'} (flips {flips}, {r.rows_moved:,} rows moved)"


def summary(checks: list[ModelCheck]) -> str:
    """A Markdown table: one row per model."""
    lines = [
        "| model | gate | rows answered | rows moved | max abs Δ | flips (fixed / cost / budget) "
        "| first error |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in checks:
        r = c.report
        if r is None:
            lines.append(f"| {c.key} | **FAIL** (never ready) | 0 | - | - | - | {c.error or ''} |")
            continue
        flips = " / ".join(f"{p.flips:,}" for p in r.operating_points.values())
        max_abs = "-" if r.max_abs is None else ("0" if r.max_abs == 0 else f"{r.max_abs:.1e}")
        verdict = "pass" if r.passed else "**FAIL**"
        error = (r.first_error or "").replace("|", "\\|")[:120]
        lines.append(
            f"| {c.key} | {verdict} | {r.rows_answered:,} / {r.rows:,} | {r.rows_moved:,} "
            f"| {max_abs} | {flips} | {error} |"
        )
    passed = sum(c.passed for c in checks)
    lines += ["", f"{passed} of {len(checks)} models pass."]
    return "\n".join(lines) + "\n"
