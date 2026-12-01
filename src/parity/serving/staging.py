"""Turn a logged MLflow model into the directory a KServe server loads.

On Charmed Kubeflow, an InferenceService's ``storageUri`` points at the run's artifact
directory in MinIO, and the storage initializer copies it to ``/mnt/models``. The harness
mounts the same directory, read-only, at the same place.

sklearn and XGBoost models are served exactly as logged: the MLflow artifact directory holds
one file the server accepts (``model.pkl``, ``model.ubj``). The check below mirrors the
server's own ``load()``: zero or several candidate files is a staging error, not a crash
inside a container.

LightGBM is the exception. lgbserver only loads ``*.bst`` (LightGBM's text model format),
while MLflow's lightgbm flavor logs a pickled scikit-learn-API model. A team serving it must
export the booster, so parity does the same (``booster_.save_model``) and then checks, in
process, that the exported file reproduces the reference scores bit for bit. A format
conversion is then never mistaken for a serving divergence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from parity import datasets, models, numerics
from parity.reference import load_native
from parity.serving.runtimes import Runtime
from parity.workspace import ModelRecord, Workspace


class StagingError(RuntimeError):
    pass


@dataclass(frozen=True)
class StagedModel:
    path: str  # host directory mounted at /mnt/models
    model_file: str  # the one file the server will load
    sha256: str
    exported: bool  # True when parity had to convert the logged artifact
    positive_index: int  # column of P(positive) when the server returns predict_proba
    export_check: dict[str, Any] | None  # in-process comparison of the export, when exported

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_dir(record: ModelRecord) -> Path:
    loc = record.artifact_location
    if not loc.startswith("file://"):
        raise StagingError(f"{record.key}: only local artifact stores are supported ({loc})")
    return Path(loc.removeprefix("file://"))


def candidate_files(directory: Path, runtime: Runtime) -> list[Path]:
    """The files the server's load() would consider, as it lists them."""
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.name.endswith(runtime.model_extensions)
    )


def golden_matrix(record: ModelRecord, ws: Workspace) -> tuple[np.ndarray, np.ndarray]:
    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    golden = pd.read_parquet(record.golden_path)
    return golden["row_id"].to_numpy(), datasets.golden_matrix(golden, schema["feature_names"])


def _export_lightgbm(record: ModelRecord, ws: Workspace) -> tuple[Path, dict[str, Any]]:
    model = load_native(record)
    out_dir = ws.staged_dir(record.dataset, record.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.bst"):
        old.unlink()
    path = out_dir / "model.bst"
    model.booster_.save_model(str(path))

    _, X = golden_matrix(record, ws)
    expected = np.asarray(models.positive_scores(model, X))
    got = np.asarray(lgb.Booster(model_file=str(path)).predict(X)).astype(expected.dtype)
    check = {
        "rows": len(X),
        "rows_differing": numerics.bitwise_differences(got, expected),
        "max_ulp": int(numerics.ulp_distance(got, expected).max()) if len(X) else 0,
    }
    return path, check


def stage(record: ModelRecord, ws: Workspace, runtime: Runtime) -> StagedModel:
    if record.task != "tabular":
        raise StagingError(f"{record.key}: only tabular models have a container path so far")
    native = load_native(record)
    positive_index = models.positive_index(native)

    if record.flavor == "lightgbm":
        path, check = _export_lightgbm(record, ws)
        staged = StagedModel(
            path=str(path.parent.resolve()),
            model_file=path.name,
            sha256=_sha256(path),
            exported=True,
            positive_index=positive_index,
            export_check=check,
        )
    else:
        directory = artifact_dir(record)
        files = candidate_files(directory, runtime)
        if len(files) != 1:
            names = [f.name for f in files] or "none"
            raise StagingError(
                f"{record.key}: {runtime.name} needs exactly one of "
                f"{', '.join(runtime.model_extensions)} in {directory}, found {names}"
            )
        staged = StagedModel(
            path=str(directory.resolve()),
            model_file=files[0].name,
            sha256=_sha256(files[0]),
            exported=False,
            positive_index=positive_index,
            export_check=None,
        )
    sidecar = ws.staged_dir(record.dataset, record.model) / "staging.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(staged.as_dict(), indent=2) + "\n")
    return staged
