"""End to end through a real sklearnserver container: stage, serve, replay, compare.

Skipped unless Docker is available and the image is already present locally (CI pulls it
first; the tests never pull ~1 GB on their own).
"""

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from parity import build, compare, datasets, reference
from parity.config import Corpus, TabularDataset
from parity.serving import container, harness
from parity.serving.protocol import RequestConfig
from parity.serving.runtimes import RUNTIMES
from parity.workspace import Workspace

IMAGE = RUNTIMES["sklearnserver"].images["upstream"]


def _image_present() -> bool:
    if not container.docker_available():
        return False
    proc = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return proc.returncode == 0


pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(not _image_present(), reason=f"needs docker and {IMAGE} pulled"),
]


@pytest.fixture
def served(tmp_path: Path, toy_frame: pd.DataFrame, spec: TabularDataset, corpus: Corpus):
    ws = Workspace(tmp_path / "work")
    ws.init()
    ds = datasets.encode(toy_frame, spec, {"openml_id": 0})
    sp, _ = build.materialize(corpus, spec, ds, ws, tmp_path / "lock.json", False)
    record = build.train_one(corpus, spec, "lr", ds, sp, ws, n_jobs=1)
    ws.upsert(record)
    reference.run_tabular(record, ws, repeat=1)
    configs = [RequestConfig("v1"), RequestConfig("v2", "FP64"), RequestConfig("v2", "FP32")]
    results = harness.serve_model(
        ws, record, ["upstream"], None, configs, pull=False, log=lambda _: None
    )
    return ws, results


def test_every_run_is_recorded_with_its_image_digest(served) -> None:
    _, results = served
    assert len(results) == 6  # predict and proba x three wire formats
    for r in results:
        assert r["image"]["digest"].startswith("sha256:")
        assert r["replay"]["rows_ok"] == r["replay"]["rows"]
        assert r["container"]["ready_s"] > 0


def test_v2_fp64_is_bit_identical_to_the_reference(served) -> None:
    ws, _ = served
    cmp = compare.run(ws)
    v2 = cmp.loc[(cmp["tier"] == "implementation") & (cmp["wire"] == "v2-fp64")]
    assert len(v2) == 1
    assert int(v2["rows_differing"].iloc[0]) == 0
    assert not bool(v2["divergent"].iloc[0])


def test_v1_null_changes_exactly_the_rows_with_a_missing_categorical(served) -> None:
    """KServe builds V1 input with np.array(instances): one null makes it an object array of
    None, which SimpleImputer(missing_values=np.nan) does not see as missing, so the one-hot
    encoder treats the value as an unseen category (docs/design.md, section 6)."""
    ws, _ = served
    record = next(iter(ws.read_index().values()))
    golden = pd.read_parquet(record.golden_path)
    missing_cat = golden["colour"].isna().to_numpy()
    assert missing_cat.any()  # the toy frame has missing categorical values
    ref = pd.read_parquet(ws.reference_dir(record.dataset) / "lr.parquet")
    served_v1 = pd.read_parquet(
        ws.served_dir("container.kserve.upstream.proba.v1.null.b32", record.dataset) / "lr.parquet"
    )
    moved = served_v1["out_1"].to_numpy() != ref["score"].to_numpy()
    assert (moved == missing_cat).all()


def test_fp32_moves_logistic_regression_scores(served) -> None:
    ws, _ = served
    cmp = compare.run(ws)
    fp32 = cmp.loc[cmp["config_factor"] == "fp32"]
    assert len(fp32) == 1
    assert int(fp32["rows_differing"].iloc[0]) > 0


def test_served_labels_equal_the_reference_predict(served) -> None:
    ws, _ = served
    cmp = compare.run(ws)
    # V2 FP64 only: over V1 the null mechanism above may legitimately move a label.
    labels = cmp.loc[(cmp["output_kind"] == "label") & (cmp["wire"] == "v2-fp64")]
    assert len(labels) == 1
    assert int(labels["label_vs_predict_rows"].iloc[0]) == 0
