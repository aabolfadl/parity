"""The two transformer classifiers: build (pin, log to MLflow) and reference (reload, record).

Needs the ``text`` extra (``uv sync --extra text``): CPU-only torch and transformers, pinned to
the versions inside KServe 0.17's huggingfaceserver.

The reference scores one example per forward pass (batch size 1, so no padding). That is the
cleanest definition of "the model's answer": padding and batch composition change the shapes
of the matrix products and can move the last bits. Batch size is a serving factor, measured
later, not part of the reference.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.transformers as mlflow_transformers
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from parity import datasets, lock, provenance
from parity.config import Corpus, TextTask
from parity.workspace import ModelRecord, Workspace

Log = Callable[[str], None]
REQUIREMENTS = ["mlflow", "torch", "transformers", "tokenizers", "numpy"]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _golden_ids(task: TextTask, n_rows: int, corpus: Corpus) -> NDArray[np.int64]:
    size = corpus.golden_rows_for(task)
    if size == "all" or size >= n_rows:
        return np.arange(n_rows, dtype=np.int64)
    rng = np.random.default_rng(datasets.dataset_seed(corpus.seed, task.name))
    return np.sort(rng.choice(n_rows, size=size, replace=False)).astype(np.int64)


def build_one(
    corpus: Corpus, task: TextTask, ws: Workspace, lock_path: Path, update_lock: bool
) -> tuple[ModelRecord, str]:
    from huggingface_hub import hf_hub_download  # pyright: ignore[reportMissingImports]
    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    hf_cache = str(ws.cache / "hf")
    data_path = Path(
        hf_hub_download(
            repo_id=task.dataset_repo,
            repo_type="dataset",
            filename=task.dataset_file,
            revision=task.dataset_revision,
            cache_dir=hf_cache,
        )
    )
    frame = pd.read_parquet(data_path)
    ids = _golden_ids(task, len(frame), corpus)
    golden = frame.iloc[ids][[*task.text_fields, task.label_field]].reset_index(drop=True)
    golden = golden.rename(columns={task.label_field: "label"})
    golden.insert(0, "row_id", ids)

    entry = {
        "dataset_repo": task.dataset_repo,
        "dataset_revision": task.dataset_revision,
        "dataset_file": task.dataset_file,
        "file_sha256": _file_sha256(data_path),
        "rows": len(frame),
        "golden_rows": len(ids),
        "golden_ids_sha256": datasets.ids_sha256(ids),
        "model": task.model,
        "model_revision": task.model_revision,
    }
    status = lock.check_and_update(lock_path, "text", task.name, entry, update_lock)

    out = ws.corpus_dir(task.name)
    out.mkdir(parents=True, exist_ok=True)
    schema = {"name": task.name, "text_fields": task.text_fields, "labels": task.labels}
    (out / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    golden_path = out / "golden.parquet"
    golden.to_parquet(golden_path, index=False)

    tokenizer = AutoTokenizer.from_pretrained(
        task.model, revision=task.model_revision, cache_dir=hf_cache
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        task.model, revision=task.model_revision, cache_dir=hf_cache
    )
    with mlflow.start_run(
        experiment_id=ws.experiment(task.name), run_name=f"{task.name}/transformers"
    ) as run:
        mlflow.set_tags(
            {
                "parity.corpus_version": str(corpus.version),
                "parity.dataset": task.name,
                "parity.model": task.model,
                "parity.model_revision": task.model_revision,
                "parity.kserve_runtime": "huggingfaceserver",
            }
        )
        mlflow.log_params({"dataset": task.name, "hf_model": task.model, "n_golden": len(ids)})
        mlflow.log_dict({str(k): v for k, v in model.config.id2label.items()}, "id2label.json")
        mlflow.log_dict(provenance.environment(), "environment.json")
        info = mlflow_transformers.log_model(
            transformers_model={"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            pip_requirements=provenance.pinned(REQUIREMENTS),
        )
        logged = mlflow.get_logged_model(info.model_id)

    record = ModelRecord(
        task="text",
        dataset=task.name,
        model=task.model.split("/")[-1],
        flavor="transformers",
        runtime="huggingfaceserver",
        model_uri=info.model_uri,
        model_id=info.model_id,
        run_id=run.info.run_id,
        artifact_location=logged.artifact_location,
        golden_path=str(golden_path.resolve()),
        n_golden=len(ids),
        labels=task.labels,
        built_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    return record, status


def build_text(
    corpus: Corpus,
    ws: Workspace,
    lock_path: Path,
    names: list[str] | None,
    update_lock: bool,
    log: Log,
) -> list[ModelRecord]:
    ws.init()
    tasks = [corpus.text_task(n) for n in names] if names else corpus.text
    built: list[ModelRecord] = []
    for task in tasks:
        record, status = build_one(corpus, task, ws, lock_path, update_lock)
        ws.upsert(record)
        built.append(record)
        log(
            f"[bold]{task.name}[/]: {record.n_golden} golden rows (lock: {status})"
            f" -> {record.model_uri}"
        )
    return built


def _logits(model: Any, tokenizer: Any, rows: list[tuple[str, ...]]) -> NDArray[np.float32]:
    import torch  # pyright: ignore[reportMissingImports]

    out: list[NDArray[np.float32]] = []
    with torch.inference_mode():
        for texts in rows:
            enc = tokenizer(*texts, return_tensors="pt", truncation=True)
            out.append(model(**enc).logits[0].numpy())
    return np.stack(out)


def run_reference(record: ModelRecord, ws: Workspace, repeat: int) -> dict[str, Any]:
    import torch  # pyright: ignore[reportMissingImports]

    from parity.reference import bitwise_differences

    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    golden = pd.read_parquet(record.golden_path)
    rows = [tuple(str(v) for v in r) for r in golden[schema["text_fields"]].itertuples(index=False)]

    def load() -> tuple[Any, Any]:
        parts = mlflow_transformers.load_model(record.model_uri, return_type="components")
        if not isinstance(parts, dict):
            raise TypeError(f"{record.key}: expected model components from MLflow")
        parts["model"].eval()
        return parts["model"], parts["tokenizer"]

    t0 = time.perf_counter()
    model, tokenizer = load()
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    logits = _logits(model, tokenizer, rows)
    score_s = time.perf_counter() - t0

    rows_differing = 0
    for _ in range(repeat - 1):
        m2, t2 = load()
        rows_differing = max(rows_differing, bitwise_differences(logits, _logits(m2, t2, rows)))

    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    class_names = [model.config.id2label[i].lower() for i in range(logits.shape[1])]
    predicted = [class_names[i] for i in logits.argmax(axis=1)]
    dataset_labels: list[str] = schema["labels"]
    truth = [dataset_labels[int(i)] for i in golden["label"]]

    out = pd.DataFrame({"row_id": golden["row_id"], "label": truth, "decision": predicted})
    for j, name in enumerate(class_names):
        out[f"logit_{name}"] = logits[:, j].astype(np.float64)
        out[f"prob_{name}"] = probs[:, j].astype(np.float64)

    accuracy = float(np.mean(np.array(predicted) == np.array(truth)))
    sidecar: dict[str, Any] = {
        "record": record.model_dump(mode="json"),
        "rows": len(out),
        "score_dtype": str(logits.dtype),
        "classes": class_names,
        "batch_size": 1,
        "timing_s": {"load": round(load_s, 4), "score": round(score_s, 4)},
        "self_consistency": {"repeats": repeat, "rows_differing": rows_differing},
        "accuracy": accuracy,
        "environment": provenance.environment(),
    }
    out_dir = ws.reference_dir(record.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"{record.model}.parquet", index=False)
    (out_dir / f"{record.model}.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar
