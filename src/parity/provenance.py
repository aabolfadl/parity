"""Record the exact software and hardware behind every number.

"Measure before you claim": library versions, BLAS/OpenMP thread pools, CPU model and thread
environment variables travel with every reference record, so a result can be traced to the
software that produced it.
"""

from __future__ import annotations

import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from threadpoolctl import threadpool_info

PACKAGES = (
    "serving-parity",
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "mlflow",
    "cloudpickle",
    "torch",
    "transformers",
    "tokenizers",
)
THREAD_ENV = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def pinned(names: list[str]) -> list[str]:
    """``name==version`` lines for the installed versions, for an MLflow requirements file."""
    return [f"{n}=={v}" for n, v in package_versions(tuple(names)).items()]


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def git_state(path: Path) -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(path), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {}
    return {"commit": sha, "dirty": dirty}


def environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "thread_env": {k: os.environ[k] for k in THREAD_ENV if k in os.environ},
        "packages": package_versions(),
        "threadpools": [
            {k: info.get(k) for k in ("user_api", "internal_api", "version", "num_threads")}
            for info in threadpool_info()
        ],
        "git": git_state(Path(__file__).resolve().parent),
    }
    try:
        import torch  # pyright: ignore[reportMissingImports]

        env["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return env
