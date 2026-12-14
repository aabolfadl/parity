"""Run a KServe model server as a container, and record exactly what is inside the image.

A container is started the way the charm's ServingRuntime starts the pod: the image's own
entrypoint, the runtime's arguments, the model directory at ``/mnt/models`` (read-only, as the
storage initializer leaves it), 1 CPU, 2 GiB, the image's non-root user, no capabilities and
no privilege escalation. For a rock the entrypoint is ``pebble enter --args <service>``, so the
arguments reach the server just as Kubernetes ``args`` do.

Everything goes through the ``docker`` CLI, so there is no SDK dependency, and every command
can be pasted into a terminal to reproduce a run by hand.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from parity.serving.runtimes import CPU_LIMIT, HTTP_PORT, MEMORY_LIMIT, MODEL_DIR


class DockerError(RuntimeError):
    pass


class ServerFailedError(RuntimeError):
    """The server exited or never became ready. ``logs`` holds its output."""

    def __init__(self, message: str, logs: str) -> None:
        super().__init__(f"{message}\n--- container logs (last 40 lines) ---\n{_tail(logs)}")
        self.logs = logs


def _tail(text: str, lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-lines:])


def docker(*args: str, timeout: float = 600, check: bool = True) -> str:
    try:
        proc = subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout, check=False
        )
    except FileNotFoundError as e:
        raise DockerError("the docker CLI is not installed") from e
    if check and proc.returncode != 0:
        raise DockerError(f"docker {' '.join(args[:2])} failed: {proc.stderr.strip()}")
    return proc.stdout


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        docker("info", "--format", "{{.ServerVersion}}", timeout=20)
    except (DockerError, subprocess.TimeoutExpired):
        return False
    return True


def image_present(ref: str) -> bool:
    """Whether the image is in the local store. For a missing image, ``docker image inspect``
    exits 1 and still prints ``[]``, so the output alone isn't an answer."""
    out = docker("image", "inspect", ref, check=False, timeout=60).strip()
    return bool(out) and bool(json.loads(out))


def ensure_image(ref: str, pull: bool) -> None:
    if image_present(ref):
        return
    if not pull:
        raise DockerError(f"image {ref} is not present locally (pass --pull to fetch it)")
    docker("pull", "--quiet", ref, timeout=3600)


# Runs inside the image with the image's own Python. Standard library only.
_PROBE = r"""
import hashlib, importlib.metadata as md, io, json, os, platform, sys, contextlib
out = {"python": platform.python_version(), "implementation": sys.implementation.name,
       "executable": sys.executable, "machine": platform.machine()}
out["packages"] = dict(sorted((d.metadata["Name"].lower(), d.version) for d in md.distributions()))
try:
    out["os_release"] = dict(
        line.split("=", 1) for line in open("/etc/os-release").read().splitlines() if "=" in line)
    out["os_release"] = {k: v.strip('"') for k, v in out["os_release"].items()
                         if k in ("ID", "VERSION_ID", "PRETTY_NAME")}
except OSError:
    out["os_release"] = None
manifest = "/usr/share/rocks/dpkg.query"
if os.path.exists(manifest):
    data = open(manifest, "rb").read()
    out["rock_manifest"] = {"path": manifest, "sha256": hashlib.sha256(data).hexdigest(),
                            "packages": max(0, len(data.decode(errors="replace").splitlines()) - 1)}
else:
    out["rock_manifest"] = None
try:
    import numpy
    cfg = numpy.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    out["numpy_blas"] = {k: blas.get(k) for k in ("name", "version", "openblas configuration")}
except Exception as e:  # numpy missing or too old for mode="dicts"
    out["numpy_blas"] = {"error": repr(e)}
print(json.dumps(out))
"""


def image_info(ref: str) -> dict[str, Any]:
    """The image's identity and configuration, plus what its Python environment contains."""
    raw = json.loads(docker("image", "inspect", ref, timeout=60))[0]
    config = raw.get("Config") or {}
    info: dict[str, Any] = {
        "ref": ref,
        "id": raw.get("Id"),
        "repo_digests": raw.get("RepoDigests") or [],
        "created": raw.get("Created"),
        "architecture": raw.get("Architecture"),
        "size_bytes": raw.get("Size"),
        "user": config.get("User") or "",
        "entrypoint": config.get("Entrypoint"),
        "cmd": config.get("Cmd"),
    }
    probe = docker(
        "run",
        "--rm",
        "--network",
        "none",
        "--entrypoint",
        "python",
        ref,
        "-c",
        _PROBE,
        timeout=180,
    )
    info["environment"] = json.loads(probe.strip().splitlines()[-1])
    return info


def digest_of(info: dict[str, Any]) -> str | None:
    digests = info.get("repo_digests") or []
    return digests[0].split("@", 1)[1] if digests else None


@dataclass
class ServerContainer:
    """One model server. Use as a context manager: it is always removed on exit."""

    image: str
    args: list[str]
    env: dict[str, str]
    model_dir: Path
    grpc_port_in: int | None = None  # the container's gRPC port, published when given
    name: str = field(default_factory=lambda: f"parity-{uuid.uuid4().hex[:10]}")
    container_id: str | None = None
    port: int | None = None
    grpc_port: int | None = None
    started_at: float = 0.0

    def run_args(self) -> list[str]:
        env_flags = [x for k, v in sorted(self.env.items()) for x in ("--env", f"{k}={v}")]
        return [
            "run", "--detach",
            "--name", self.name,
            "--label", "parity=server",
            "--cpus", CPU_LIMIT,
            "--memory", MEMORY_LIMIT,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--volume", f"{self.model_dir.resolve()}:{MODEL_DIR}:ro",
            "--publish", f"127.0.0.1::{HTTP_PORT}",
            *(["--publish", f"127.0.0.1::{self.grpc_port_in}"] if self.grpc_port_in else []),
            *env_flags,
            self.image,
            *self.args,
        ]  # fmt: skip

    def start(self) -> None:
        self.container_id = docker(*self.run_args(), timeout=120).strip()
        self.started_at = time.perf_counter()
        self.port = self._host_port(HTTP_PORT)
        if self.grpc_port_in:
            self.grpc_port = self._host_port(self.grpc_port_in)

    def _host_port(self, container_port: int) -> int:
        if self.container_id is None:
            raise RuntimeError("container not started")
        mapping = docker("port", self.container_id, f"{container_port}/tcp", timeout=30).strip()
        return int(mapping.splitlines()[0].rsplit(":", 1)[1])

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise RuntimeError("container not started")
        return f"http://127.0.0.1:{self.port}"

    @property
    def grpc_target(self) -> str | None:
        return f"127.0.0.1:{self.grpc_port}" if self.grpc_port is not None else None

    def running(self) -> bool:
        if self.container_id is None:
            return False
        state = docker(
            "inspect", "--format", "{{.State.Running}}", self.container_id, check=False
        ).strip()
        return state == "true"

    def logs(self) -> str:
        if self.container_id is None:
            return ""
        proc = subprocess.run(
            ["docker", "logs", self.container_id],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        text = proc.stdout + proc.stderr
        # A rock's entrypoint is `pebble enter` without --verbose: the container log holds only
        # Pebble's own lines, and the server's output (access log, tracebacks) stays in
        # Pebble's buffer. Fetch it from there when the container is still running.
        if "[pebble]" in text and self.running():
            buffered = subprocess.run(
                ["docker", "exec", self.container_id, "/bin/pebble", "logs", "-n", "200"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if buffered.returncode == 0:
                text += "\n--- pebble logs ---\n" + buffered.stdout
        return text

    def wait_ready(self, model_name: str, timeout: float = 180) -> float:
        """Poll the V2 model-ready endpoint; return seconds from start to ready."""
        url = f"{self.base_url}/v2/models/{model_name}/ready"
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            try:
                if requests.get(url, timeout=2).status_code == 200:
                    return time.perf_counter() - self.started_at
            except requests.RequestException:
                pass
            if not self.running():
                raise ServerFailedError(f"{self.image} exited before becoming ready", self.logs())
            time.sleep(0.25)
        raise ServerFailedError(f"{self.image} not ready after {timeout:.0f}s", self.logs())

    def stop(self) -> None:
        if self.container_id is not None:
            docker("rm", "--force", self.container_id, check=False, timeout=60)
            self.container_id = None

    def __enter__(self) -> ServerContainer:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()
