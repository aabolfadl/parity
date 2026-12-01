"""The reference path must be lossless.

Train every model family on a synthetic dataset, log it to a throwaway MLflow store, reload it
through the reference path, and require the recorded scores to be bit-identical to the scores
of a freshly trained in-memory model. If this fails, the reference itself is moving and no
serving comparison can be trusted.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from parity import build, datasets, models, numerics, reference
from parity.config import MODEL_KINDS, Corpus, ModelKind, TabularDataset
from parity.workspace import Workspace


@pytest.fixture
def built(tmp_path: Path, toy_frame: pd.DataFrame, spec: TabularDataset, corpus: Corpus):
    ws = Workspace(tmp_path / "work")
    ws.init()
    ds = datasets.encode(toy_frame, spec, {"openml_id": 0})
    sp, status = build.materialize(corpus, spec, ds, ws, tmp_path / "lock.json", False)
    assert status == "added"
    return ws, ds, sp


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_reference_scores_are_bit_identical(
    built, corpus: Corpus, spec: TabularDataset, kind: ModelKind
) -> None:
    ws, ds, sp = built
    record = build.train_one(corpus, spec, kind, ds, sp, ws, n_jobs=2)
    ws.upsert(record)
    sidecar = reference.run_tabular(record, ws, repeat=2)

    assert sidecar["rows"] == len(sp.golden)
    assert sidecar["self_consistency"]["rows_differing"] == 0
    assert sidecar["pyfunc_matches_predict"] is True

    # Train the same model again in memory: training is deterministic, so it must agree.
    seed = datasets.dataset_seed(corpus.seed, spec.name)
    twin = models.build(kind, ds.categorical, seed=seed, n_jobs=2)
    models.fit(twin, kind, ds.X[sp.train], ds.y[sp.train], ds.categorical)
    twin.set_params(**reference.REFERENCE_OVERRIDES.get(kind, {}))
    expected = np.asarray(models.positive_scores(twin, ds.X[sp.golden]))
    assert sidecar["score_dtype"] == str(expected.dtype)

    recorded = pd.read_parquet(ws.reference_dir(spec.name) / f"{kind}.parquet")
    assert recorded["row_id"].tolist() == sp.golden.tolist()
    got = recorded["score"].to_numpy().astype(expected.dtype)
    assert numerics.bitwise_differences(got, expected) == 0

    # Decisions are exactly score >= frozen threshold.
    assert record.thresholds is not None
    for policy, t in record.thresholds.as_dict().items():
        assert np.array_equal(recorded[f"decision_{policy}"].to_numpy(), recorded["score"] >= t)


def test_forest_reference_is_single_threaded_and_jitter_is_recorded(
    built, corpus: Corpus, spec: TabularDataset
) -> None:
    ws, ds, sp = built
    record = build.train_one(corpus, spec, "rf", ds, sp, ws, n_jobs=2)
    sidecar = reference.run_tabular(record, ws, repeat=3)
    assert sidecar["reference_overrides"] == {"n_jobs": 1}
    noise = sidecar["threading_noise"]
    assert noise["as_logged"] == {"n_jobs": 2}
    assert noise["runs"] >= 3
    assert set(noise["max_decision_flips"]) == {"fixed", "cost", "budget"}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ulp_distance(dtype: type) -> None:
    x = np.array([0.0, 0.1, 1.0, -0.5, 1e-30], dtype=dtype)
    up = np.nextafter(x, np.array(np.inf, dtype=dtype))
    up2 = np.nextafter(up, np.array(np.inf, dtype=dtype))
    assert numerics.ulp_distance(x, x).tolist() == [0] * 5
    assert numerics.ulp_distance(x, up).tolist() == [1] * 5
    assert numerics.ulp_distance(up2, x).tolist() == [2] * 5
    # Across zero: the smallest positive and smallest negative subnormals are 2 ULP apart.
    tiny = np.array([np.nextafter(dtype(0), dtype(1))], dtype=dtype)
    assert numerics.ulp_distance(tiny, -tiny).tolist() == [2]


def test_bitwise_differences_sees_one_ulp() -> None:
    a = np.array([0.25, 0.5], dtype=np.float32)
    b = a.copy()
    b[1] = np.nextafter(b[1], np.float32(1))
    assert numerics.bitwise_differences(a, a.copy()) == 0
    assert numerics.bitwise_differences(a, b) == 1
