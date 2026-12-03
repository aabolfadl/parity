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


def _stage_text(record: ModelRecord, ws: Workspace) -> StagedModel:
    """One Hugging Face directory (config, weights, tokenizer) from the MLflow transformers
    artifact, which keeps the model under ``model/`` and the tokenizer under
    ``components/tokenizer/``. huggingfaceserver loads it with AutoModel/AutoTokenizer, so the
    copy is checked the same way, in process, against the reference logits."""
    import shutil

    src = artifact_dir(record)
    out = ws.staged_dir(record.dataset, record.model) / "hf"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for part in (src / "model", src / "components" / "tokenizer"):
        if not part.is_dir():
            raise StagingError(f"{record.key}: {part} missing from the MLflow artifact")
        for f in part.iterdir():
            if f.is_file():
                shutil.copy2(f, out / f.name)
    weights = out / "model.safetensors"
    if not weights.exists():
        raise StagingError(f"{record.key}: no model.safetensors in {src / 'model'}")
    return StagedModel(
        path=str(out.resolve()),
        model_file=weights.name,
        sha256=_sha256(weights),
        exported=True,
        positive_index=-1,  # several classes; the comparator works on logits and labels
        export_check=_check_text(record, ws, out),
    )


def _check_text(
    record: ModelRecord, ws: Workspace, directory: Path, rows: int = 50
) -> dict[str, Any]:
    import torch  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    golden = pd.read_parquet(record.golden_path).head(rows)
    ref = pd.read_parquet(ws.reference_dir(record.dataset) / f"{record.model}.parquet").head(rows)
    model = AutoModelForSequenceClassification.from_pretrained(directory).eval()
    tokenizer = AutoTokenizer.from_pretrained(directory)
    names = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    got = []
    with torch.inference_mode():
        for texts in golden[schema["text_fields"]].itertuples(index=False):
            enc = tokenizer(*[str(t) for t in texts], return_tensors="pt", truncation=True)
            got.append(model(**enc).logits[0].numpy())
    got_arr = np.stack(got)
    expected = ref[[f"logit_{n}" for n in names]].to_numpy().astype(np.float32)
    return {
        "rows": len(got_arr),
        "rows_differing": numerics.bitwise_differences(got_arr.astype(np.float32), expected),
        "max_ulp": int(numerics.ulp_distance(got_arr.astype(np.float32), expected).max()),
    }


def stage(record: ModelRecord, ws: Workspace, runtime: Runtime) -> StagedModel:
    if record.task == "text":
        staged = _stage_text(record, ws)
        sidecar = ws.staged_dir(record.dataset, record.model) / "staging.json"
        sidecar.write_text(json.dumps(staged.as_dict(), indent=2) + "\n")
        return staged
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


def load_staged(record: ModelRecord, ws: Workspace) -> StagedModel:
    """A model staged earlier (staging.json), after checking its file still has the recorded
    SHA-256: where the MLflow artifact is absent, as on the cluster's node for the text models
    (scripts/stage_text_from_hub.py rebuilds their directories byte for byte)."""
    sidecar = ws.staged_dir(record.dataset, record.model) / "staging.json"
    staged = StagedModel(**json.loads(sidecar.read_text()))
    path = Path(staged.path) / staged.model_file
    if _sha256(path) != staged.sha256:
        raise StagingError(f"{record.key}: {path} does not match its recorded SHA-256")
    return staged
