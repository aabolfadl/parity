"""Staging hands each server exactly one loadable file, and a conversion never moves a score."""

import json
from pathlib import Path

import pandas as pd
import pytest

from parity import build, datasets
from parity.config import Corpus, TabularDataset
from parity.serving import staging
from parity.serving.runtimes import RUNTIMES
from parity.workspace import Workspace


@pytest.fixture
def built(tmp_path: Path, toy_frame: pd.DataFrame, spec: TabularDataset, corpus: Corpus):
    ws = Workspace(tmp_path / "work")
    ws.init()
    ds = datasets.encode(toy_frame, spec, {"openml_id": 0})
    sp, _ = build.materialize(corpus, spec, ds, ws, tmp_path / "lock.json", False)
    return ws, ds, sp


@pytest.mark.parametrize(
    ("kind", "runtime", "model_file"),
    [("lr", "sklearnserver", "model.pkl"), ("xgb", "xgbserver", "model.ubj")],
)
def test_sklearn_and_xgboost_are_served_as_logged(
    built, corpus: Corpus, spec: TabularDataset, kind, runtime, model_file
) -> None:
    ws, ds, sp = built
    record = build.train_one(corpus, spec, kind, ds, sp, ws, n_jobs=2)
    staged = staging.stage(record, ws, RUNTIMES[runtime])
    assert not staged.exported
    assert staged.model_file == model_file
    assert Path(staged.path) == staging.artifact_dir(record).resolve()
    assert staged.positive_index == 1
    sidecar = json.loads((ws.staged_dir(spec.name, kind) / "staging.json").read_text())
    assert sidecar["sha256"] == staged.sha256


def test_lightgbm_export_reproduces_the_reference_bit_for_bit(
    built, corpus: Corpus, spec: TabularDataset
) -> None:
    ws, ds, sp = built
    record = build.train_one(corpus, spec, "lgbm", ds, sp, ws, n_jobs=2)
    staged = staging.stage(record, ws, RUNTIMES["lgbserver"])
    assert staged.exported
    assert staged.model_file == "model.bst"
    assert staging.candidate_files(Path(staged.path), RUNTIMES["lgbserver"]) == [
        Path(staged.path) / "model.bst"
    ]
    assert staged.export_check == {"rows": len(sp.golden), "rows_differing": 0, "max_ulp": 0}


def test_extra_candidate_files_are_a_staging_error(
    built, corpus: Corpus, spec: TabularDataset
) -> None:
    # MLflow writes input_example.json and serving_input_example.json when a model is logged
    # with an input example, and xgbserver accepts any *.json as a model file.
    ws, ds, sp = built
    record = build.train_one(corpus, spec, "xgb", ds, sp, ws, n_jobs=2)
    (staging.artifact_dir(record) / "input_example.json").write_text("{}")
    with pytest.raises(staging.StagingError, match="exactly one"):
        staging.stage(record, ws, RUNTIMES["xgbserver"])


def test_missing_model_file_is_a_staging_error(built, corpus: Corpus, spec: TabularDataset) -> None:
    ws, ds, sp = built
    record = build.train_one(corpus, spec, "lr", ds, sp, ws, n_jobs=2)
    # A pickled sklearn model offered to xgbserver: no *.bst, *.json or *.ubj anywhere.
    with pytest.raises(staging.StagingError, match="found none"):
        staging.stage(record, ws, RUNTIMES["xgbserver"])
