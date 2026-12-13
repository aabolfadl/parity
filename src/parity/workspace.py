"""Where everything lives on disk, and the index of built models.

<workdir>/
  cache/openml, cache/hf     downloaded datasets and models
  mlflow.db, mlartifacts/    the MLflow tracking store (SQLite) and artifact root
  corpus/index.json          one ModelRecord per (dataset, model)
  corpus/<dataset>/          schema.json and golden.parquet
  reference/<dataset>/       <model>.parquet (per-row records) and <model>.json (sidecar)
  staged/<dataset>/<model>/  what a KServe server loads, when it differs from the MLflow
                             artifact (LightGBM's model.bst), and staging.json
  images/                    one JSON per image: digest, configuration, packages inside
  served/<path>/<dataset>/   <model>.parquet (per-row served outputs) and <model>.json
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from parity.thresholds import Thresholds


class ModelRecord(BaseModel):
    task: Literal["tabular", "text"]
    dataset: str
    model: str
    flavor: str
    runtime: str
    model_uri: str
    model_id: str
    run_id: str
    artifact_location: str
    golden_path: str
    n_golden: int
    thresholds: Thresholds | None = None
    labels: list[str] | None = None
    metrics: dict[str, float] = {}
    built_at: str

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.model}"


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def cache(self) -> Path:
        return self.root / "cache"

    @property
    def tracking_uri(self) -> str:
        return f"sqlite:///{(self.root / 'mlflow.db').resolve()}"

    @property
    def artifact_root(self) -> Path:
        return (self.root / "mlartifacts").resolve()

    def corpus_dir(self, dataset: str) -> Path:
        return self.root / "corpus" / dataset

    def reference_dir(self, dataset: str) -> Path:
        return self.root / "reference" / dataset

    def staged_dir(self, dataset: str, model: str) -> Path:
        return self.root / "staged" / dataset / model

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    def served_dir(self, path_id: str, dataset: str) -> Path:
        return self.root / "served" / path_id / dataset

    @property
    def index_path(self) -> Path:
        return self.root / "corpus" / "index.json"

    def init(self) -> None:
        import mlflow  # the research extra; the gate needs no MLflow

        for p in (self.cache, self.root / "corpus", self.root / "reference", self.artifact_root):
            p.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(self.tracking_uri)

    def experiment(self, dataset: str) -> str:
        """The MLflow experiment of one dataset, created with an artifact root in the workdir."""
        from mlflow.tracking import MlflowClient

        name = f"parity/{dataset}"
        client = MlflowClient(self.tracking_uri)
        exp = client.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        return client.create_experiment(
            name, artifact_location=(self.artifact_root / dataset).as_uri()
        )

    def read_index(self) -> dict[str, ModelRecord]:
        if not self.index_path.exists():
            return {}
        raw: list[dict[str, Any]] = json.loads(self.index_path.read_text())
        records = [ModelRecord.model_validate(r) for r in raw]
        return {r.key: r for r in records}

    def write_index(self, records: dict[str, ModelRecord]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = [records[k].model_dump(mode="json") for k in sorted(records)]
        self.index_path.write_text(json.dumps(ordered, indent=2) + "\n")

    def upsert(self, record: ModelRecord) -> None:
        records = self.read_index()
        records[record.key] = record
        self.write_index(records)
