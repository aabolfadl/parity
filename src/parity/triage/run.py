"""Which served runs to triage, where to run each one, and the loop that does it.

Every divergent run is triaged (``compare_one`` decides what is divergent, as the RQ1 tables
do), plus a sample of non-divergent runs as *controls*: on those the walk must find no cause,
which is how triage itself is checked for false positives.

A run is triaged in the image it was served from, pinned by digest. On a laptop that's
``docker run`` when the image is present; for an InferenceService whose image only the cluster
has (MLServer, the rock-stable builds), triage runs in a pod on the cluster from the same image
digest, which also puts the runner on the node's CPU. One pod is created per image and reused.
"""

from __future__ import annotations

import fnmatch
import json
import random
import subprocess
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from parity.compare import compare_one, served_runs
from parity.serving.runtimes import CPU_LIMIT
from parity.triage.executors import DockerExecutor, Executor, triage_pod
from parity.triage.textwalk import run_text_walk
from parity.triage.walk import run_walk, write
from parity.workspace import Workspace

Where = Literal["auto", "docker", "pod"]
Log = Callable[[str], None]


@dataclass
class Job:
    sidecar: dict[str, Any]
    parquet: Path | None
    control: bool

    @property
    def key(self) -> str:
        rec = self.sidecar["record"]
        return f"{self.sidecar['path']}/{rec['dataset']}/{rec['model']}"


def image_ref(sidecar: dict[str, Any]) -> str:
    """The image the run was served from, pinned: a local image id for a container run, the
    digest the pod pulled for an InferenceService."""
    image = sidecar.get("image") or {}
    ref = image.get("ref") or ""
    if sidecar.get("isvc") and "@" in ref:
        return ref.removeprefix("index.")
    return image.get("id") or ref


def docker_has(ref: str) -> bool:
    proc = subprocess.run(["docker", "image", "inspect", ref], capture_output=True)
    return proc.returncode == 0


def select(
    ws: Workspace,
    pattern: str = "*",
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    controls: int = 0,
    seed: int = 0,
    text: bool = False,
) -> list[Job]:
    """Divergent runs (tabular, or text with ``text``), plus ``controls`` quiet ones."""
    divergent, quiet = [], []
    for sidecar, parquet in served_runs(ws):
        rec = sidecar["record"]
        if (rec.get("task") == "text") != text:
            continue
        # A text run is walked in logits; its probability and label runs are functions of them
        # (softmax rounded to four decimals, argmax), so the logits walk explains those too.
        if text and sidecar.get("method") != "logits":
            continue
        if not fnmatch.fnmatch(sidecar["path"], pattern):
            continue
        if datasets and rec["dataset"] not in datasets:
            continue
        if models and rec["model"] not in models:
            continue
        frame = pd.read_parquet(parquet) if parquet else None
        row = compare_one(sidecar, frame, ws)
        (divergent if row.get("divergent") else quiet).append(Job(sidecar, parquet, False))
    rng = random.Random(seed)
    picked = rng.sample(quiet, min(controls, len(quiet)))
    for job in picked:
        job.control = True
    return divergent + picked


def _done(ws: Workspace, job: Job) -> bool:
    rec = job.sidecar["record"]
    return (
        ws.root / "triage" / job.sidecar["path"] / rec["dataset"] / f"{rec['model']}.json"
    ).exists()


def run(
    ws: Workspace,
    jobs: list[Job],
    where: Where = "auto",
    namespace: str = "kubeflow-user-example-com",
    skip_done: bool = True,
    log: Log = print,
    cpu: str = CPU_LIMIT,
) -> Iterator[dict[str, Any]]:
    todo = [j for j in jobs if not (skip_done and _done(ws, j))]
    by_image: dict[str, list[Job]] = {}
    for job in todo:
        by_image.setdefault(image_ref(job.sidecar), []).append(job)
    for ref, group in sorted(by_image.items()):
        use_pod = where == "pod" or (where == "auto" and not docker_has(ref))
        with ExitStack() as stack:
            executor: Executor
            if use_pod:
                log(f"[triage] pod from {ref} ({len(group)} runs)")
                executor = stack.enter_context(triage_pod(ref, namespace, cpu=cpu))
            else:
                log(f"[triage] docker {ref} ({len(group)} runs)")
                executor = DockerExecutor(ref, cpus=cpu)
            for job in group:
                frame = pd.read_parquet(job.parquet) if job.parquet else None
                try:
                    if job.sidecar["record"].get("task") == "text":
                        if frame is None:
                            raise ValueError("a text run without answers")
                        walk = run_text_walk(job.sidecar, frame, ws, executor)
                    else:
                        walk = run_walk(job.sidecar, frame, ws, executor)
                except Exception as e:  # one broken run must not stop the sweep
                    log(f"[triage] {job.key}: FAILED {type(e).__name__}: {e}")
                    continue
                walk.record["control"] = job.control
                target = write(ws, walk)
                r = walk.record
                log(
                    f"[triage] {job.key}: cause={r['cause']} contributors={r['contributors']} "
                    f"explained={r['explained_in_process']}" + (" (control)" if job.control else "")
                )
                yield json.loads(target.read_text())
