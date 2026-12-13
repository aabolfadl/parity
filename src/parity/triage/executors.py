"""Where the runner runs: the reference environment, a serving image, or a pod on a cluster.

Each executor is only a command that starts a Python interpreter reading the runner from stdin
(``runner.BOOTSTRAP``). The request (operations plus the model files and arrays they need)
travels over stdin and the response over stdout, so no executor needs a shared filesystem: the
same triage runs on a laptop against a Docker image and on a cluster's node against a pod built
from the image the InferenceService runs.

  HostExecutor    the interpreter parity itself runs in: the reference environment
  DockerExecutor  ``docker run -i`` on a serving image, with the serving resource limits and no
                  network
  PodExecutor     ``kubectl exec -i`` into a pod: one parity creates from a serving image
                  (``TriagePod``), so the runner sees the cluster node's CPU and the image the
                  cluster really pulled
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from parity.serving.runtimes import CPU_LIMIT, MEMORY_LIMIT
from parity.triage import runner

_SOURCE = Path(runner.__file__).read_text()


class RunnerError(RuntimeError):
    pass


@dataclass
class RunnerResult:
    results: dict[str, dict[str, Any]]
    arrays: dict[str, np.ndarray[Any, Any]]
    stderr: str = ""
    seconds: float = 0.0

    def ok(self, key: str) -> bool:
        return bool(self.results.get(key, {}).get("ok"))

    def error(self, key: str) -> str | None:
        return self.results.get(key, {}).get("error")


@dataclass
class Request:
    """Operations and the blobs they read. ``add_*`` return the blob's name."""

    ops: list[dict[str, Any]] = field(default_factory=list)
    blobs: dict[str, bytes] = field(default_factory=dict)
    returns: list[str] | None = None

    def add_bytes(self, name: str, data: bytes) -> str:
        self.blobs[name] = data
        return name

    def add_array(self, name: str, array: np.ndarray[Any, Any]) -> str:
        buf = io.BytesIO()
        np.save(buf, array, allow_pickle=array.dtype == object)
        return self.add_bytes(name, buf.getvalue())

    def add_model_dir(self, directory: Path, files: list[str], dir_name: str = "model") -> None:
        names = []
        for rel in files:
            name = f"{dir_name}/{rel}"
            self.add_bytes(name, (directory / rel).read_bytes())
            names.append(name)
        self.ops.append(
            {
                "op": "files",
                "dir": dir_name,
                "blobs": names,
                "paths": {n: n.split("/", 1)[1] for n in names},
            }
        )

    def op(self, op: str, **kwargs: Any) -> None:
        self.ops.append({"op": op, **kwargs})

    def stdin(self) -> bytes:
        header = {
            "ops": self.ops,
            "blobs": [{"name": k, "size": len(v)} for k, v in self.blobs.items()],
        }
        if self.returns is not None:
            header["return"] = self.returns
        parts = [json.dumps(_SOURCE).encode(), b"\n", json.dumps(header).encode(), b"\n"]
        parts.extend(self.blobs.values())
        return b"".join(parts)


def _parse(stdout: bytes, stderr: str, seconds: float) -> RunnerResult:
    at = stdout.find(runner.MARKER)
    if at < 0:
        raise RunnerError(f"the runner gave no response; stderr ends:\n{stderr[-3000:]}")
    rest = stdout[at + len(runner.MARKER) :]
    line, _, data = rest.partition(b"\n")
    response = json.loads(line)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    offset = 0
    for blob in response["blobs"]:
        chunk = data[offset : offset + blob["size"]]
        offset += blob["size"]
        arrays[blob["name"]] = np.load(io.BytesIO(chunk), allow_pickle=True)
    return RunnerResult(response["results"], arrays, stderr[-3000:], seconds)


class Executor:
    name = "executor"

    def command(self) -> list[str]:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"executor": self.name}

    def run(self, request: Request, timeout: float = 1800) -> RunnerResult:
        started = time.monotonic()
        proc = subprocess.run(
            self.command(), input=request.stdin(), capture_output=True, timeout=timeout
        )
        stderr = proc.stderr.decode(errors="replace")
        if proc.returncode != 0 and runner.MARKER not in proc.stdout:
            raise RunnerError(f"{self.name} exited {proc.returncode}:\n{stderr[-3000:]}")
        return _parse(proc.stdout, stderr, time.monotonic() - started)


@dataclass
class HostExecutor(Executor):
    python: str = sys.executable
    name: str = "host"

    def command(self) -> list[str]:
        return [self.python, "-c", runner.BOOTSTRAP]

    def describe(self) -> dict[str, Any]:
        return {"executor": "host", "python": self.python}


@dataclass
class DockerExecutor(Executor):
    image: str
    cpus: str = CPU_LIMIT
    memory: str = MEMORY_LIMIT
    name: str = "docker"

    def command(self) -> list[str]:
        return [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--cpus",
            self.cpus,
            "--memory",
            self.memory,
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--entrypoint",
            "python",
            self.image,
            "-c",
            runner.BOOTSTRAP,
        ]

    def describe(self) -> dict[str, Any]:
        return {"executor": "docker", "image": self.image, "cpus": self.cpus}


@dataclass
class PodExecutor(Executor):
    namespace: str
    pod: str
    container: str = "main"
    python: str = "python"
    name: str = "pod"

    def command(self) -> list[str]:
        return [
            "kubectl",
            "exec",
            "-i",
            "-n",
            self.namespace,
            self.pod,
            "-c",
            self.container,
            "--",
            self.python,
            "-c",
            runner.BOOTSTRAP,
        ]

    def describe(self) -> dict[str, Any]:
        return {"executor": "pod", "namespace": self.namespace, "pod": self.pod}


@contextmanager
def triage_pod(
    image: str,
    namespace: str,
    cpu: str = CPU_LIMIT,
    memory: str = "2Gi",
    python: str = "python",
    ready_timeout: float = 900,
) -> Iterator[PodExecutor]:
    """A pod that runs ``image`` idle (its entrypoint replaced by a sleeping interpreter) with the
    serving resource limits, so the runner can be exec'd into it. Deleted on exit."""
    name = f"parity-triage-{uuid.uuid4().hex[:8]}"
    spec = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": {"app.kubernetes.io/part-of": "parity", "parity": "triage"},
            "annotations": {"sidecar.istio.io/inject": "false"},
        },
        "spec": {
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "main",
                    "image": image,
                    "command": [python, "-c", "import time\nwhile True: time.sleep(3600)"],
                    "resources": {
                        "requests": {"cpu": cpu, "memory": memory},
                        "limits": {"cpu": cpu, "memory": memory},
                    },
                }
            ],
        },
    }
    subprocess.run(
        ["kubectl", "apply", "-f", "-"],
        input=json.dumps(spec).encode(),
        check=True,
        capture_output=True,
    )
    try:
        subprocess.run(
            [
                "kubectl",
                "wait",
                "-n",
                namespace,
                f"pod/{name}",
                "--for=condition=Ready",
                f"--timeout={int(ready_timeout)}s",
            ],
            check=True,
            capture_output=True,
        )
        yield PodExecutor(namespace, name, python=python)
    finally:
        subprocess.run(
            ["kubectl", "delete", "pod", "-n", namespace, name, "--wait=false"], capture_output=True
        )
