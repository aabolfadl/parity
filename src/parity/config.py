"""The corpus definition (corpus/corpus.yaml) as typed models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelKind = Literal["lr", "rf", "hgb", "xgb", "lgbm"]
MODEL_KINDS: tuple[ModelKind, ...] = ("lr", "rf", "hgb", "xgb", "lgbm")

GoldenRows = int | Literal["all"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Splits(_Strict):
    train: float = Field(gt=0, lt=1)
    calibration: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _sums_to_one(self) -> Splits:
        if abs(self.train + self.calibration + self.test - 1.0) > 1e-9:
            raise ValueError("splits must sum to 1")
        return self


class TabularDataset(_Strict):
    name: str
    openml_id: int
    target: str
    positive: str
    drop: list[str] = []
    golden_rows: GoldenRows | None = None
    cost_ratio: float | None = Field(default=None, gt=0)
    cost_source: str = "assumed (corpus default)"
    alert_rate: float | None = Field(default=None, gt=0, lt=1)
    licence: str
    source: str
    why: str


class TextTask(_Strict):
    name: str
    model: str
    model_revision: str
    dataset_repo: str
    dataset_revision: str
    dataset_file: str
    text_fields: list[str] = Field(min_length=1, max_length=2)
    label_field: str
    labels: list[str]
    golden_rows: GoldenRows | None = None
    licence: str
    source: str
    why: str


class Corpus(_Strict):
    version: int
    seed: int
    splits: Splits
    golden_rows: GoldenRows
    cost_ratio: float = Field(gt=0)
    models: list[ModelKind]
    datasets: list[TabularDataset]
    text: list[TextTask] = []

    @model_validator(mode="after")
    def _unique_names(self) -> Corpus:
        names = [d.name for d in self.datasets] + [t.name for t in self.text]
        if len(names) != len(set(names)):
            raise ValueError("dataset and text task names must be unique")
        return self

    def dataset(self, name: str) -> TabularDataset:
        for d in self.datasets:
            if d.name == name:
                return d
        raise KeyError(f"no tabular dataset named {name!r} in the corpus")

    def text_task(self, name: str) -> TextTask:
        for t in self.text:
            if t.name == name:
                return t
        raise KeyError(f"no text task named {name!r} in the corpus")

    def golden_rows_for(self, spec: TabularDataset | TextTask) -> GoldenRows:
        return spec.golden_rows if spec.golden_rows is not None else self.golden_rows

    def cost_ratio_for(self, spec: TabularDataset) -> float:
        return spec.cost_ratio if spec.cost_ratio is not None else self.cost_ratio


def load_corpus(path: Path) -> Corpus:
    with path.open() as fh:
        return Corpus.model_validate(yaml.safe_load(fh))
