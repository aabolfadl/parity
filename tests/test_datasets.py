import numpy as np
import pandas as pd
import pytest

from parity import datasets
from parity.config import Splits, TabularDataset


def test_encode_types_codes_and_missing(toy_frame: pd.DataFrame, spec: TabularDataset) -> None:
    ds = datasets.encode(toy_frame, spec, {"openml_id": 0})
    assert ds.X.dtype == np.float64
    assert ds.feature_names == ["x1", "x2", "count", "colour", "size"]
    assert ds.categorical.tolist() == [False, False, False, True, True]
    assert ds.categories == {"colour": ["blue", "green", "red"], "size": ["L", "M", "S", "XL"]}
    # Codes follow the sorted vocabulary; missing stays NaN.
    colour = toy_frame["colour"].astype("string")
    red = (colour == "red").fillna(False).to_numpy()
    assert np.all(ds.X[red, 3] == 2.0)
    assert np.array_equal(np.isnan(ds.X[:, 3]), toy_frame["colour"].isna().to_numpy())
    assert np.array_equal(np.isnan(ds.X[:, 1]), toy_frame["x2"].isna().to_numpy())
    assert np.array_equal(ds.y, (toy_frame["outcome"] == "yes").to_numpy().astype(np.int8))


def test_encode_rejects_unknown_positive(toy_frame: pd.DataFrame, spec: TabularDataset) -> None:
    with pytest.raises(ValueError, match="positive label"):
        datasets.encode(toy_frame, spec.model_copy(update={"positive": "maybe"}), {})


def test_encode_drops_columns(toy_frame: pd.DataFrame, spec: TabularDataset) -> None:
    ds = datasets.encode(toy_frame, spec.model_copy(update={"drop": ["count"]}), {})
    assert "count" not in ds.feature_names


def test_split_is_deterministic_disjoint_and_stratified(
    toy_frame: pd.DataFrame, spec: TabularDataset
) -> None:
    ds = datasets.encode(toy_frame, spec, {})
    splits = Splits(train=0.6, calibration=0.2, test=0.2)
    a = datasets.split(ds, splits, seed=1, golden_rows=30)
    b = datasets.split(ds, splits, seed=1, golden_rows=30)
    assert all(
        np.array_equal(getattr(a, p), getattr(b, p))
        for p in ("train", "calibration", "test", "golden")
    )
    parts = [set(a.train), set(a.calibration), set(a.test)]
    assert sum(len(p) for p in parts) == ds.n_rows
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert set(a.golden) <= set(a.test)
    assert len(a.golden) == 30
    assert abs(ds.y[a.train].mean() - ds.y.mean()) < 0.02
    c = datasets.split(ds, splits, seed=2, golden_rows=30)
    assert not np.array_equal(a.train, c.train)


def test_split_all_takes_the_whole_test_part(toy_frame: pd.DataFrame, spec: TabularDataset) -> None:
    ds = datasets.encode(toy_frame, spec, {})
    sp = datasets.split(ds, Splits(train=0.6, calibration=0.2, test=0.2), 1, "all")
    assert np.array_equal(sp.golden, sp.test)


def test_dataset_seed_depends_only_on_seed_and_name() -> None:
    assert datasets.dataset_seed(5, "adult") == datasets.dataset_seed(5, "adult")
    assert datasets.dataset_seed(5, "adult") != datasets.dataset_seed(5, "credit-g")
    assert 0 <= datasets.dataset_seed(2**40, "x") < 2**31


def test_content_hash_sees_one_ulp(toy_frame: pd.DataFrame, spec: TabularDataset) -> None:
    ds = datasets.encode(toy_frame, spec, {})
    X = ds.X.copy()
    X[0, 0] = np.nextafter(X[0, 0], np.inf)
    moved = datasets.EncodedDataset(
        ds.name, X, ds.y, ds.feature_names, ds.categorical, ds.categories, ds.positive_label
    )
    assert moved.content_sha256() != ds.content_sha256()


def test_golden_frame_round_trips_through_parquet(
    tmp_path, toy_frame: pd.DataFrame, spec: TabularDataset
) -> None:
    ds = datasets.encode(toy_frame, spec, {})
    ids = np.arange(0, ds.n_rows, 7)
    path = tmp_path / "golden.parquet"
    datasets.golden_frame(ds, ids).to_parquet(path, index=False)
    back = pd.read_parquet(path)
    X = datasets.golden_matrix(back, ds.feature_names)
    assert np.array_equal(X, ds.X[ids], equal_nan=True)
    assert back["row_id"].tolist() == ids.tolist()


def test_parquet_fallback_drops_what_fetch_openml_drops() -> None:
    assert datasets.dropped_attributes({"ignore_attribute": "Time"}) == ["Time"]
    assert datasets.dropped_attributes(
        {"ignore_attribute": ["a", "b"], "row_id_attribute": "id"}
    ) == ["a", "b", "id"]
    assert datasets.dropped_attributes({"name": "credit-g"}) == []
