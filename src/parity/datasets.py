"""Fetch, encode, split and sample the tabular datasets.

Every dataset becomes one float64 matrix. Numeric columns are kept as they are and
categorical columns become integer codes (sorted category order). A missing value is NaN in
both cases. This matrix is the contract between the reference path and every serving path:
KServe's sklearn, XGBoost and LightGBM servers all take a numeric tensor, so feature
engineering lives upstream of the model, as it would behind a feature store. What parity
measures starts at "tensor in" and ends at "score out".
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from parity.config import GoldenRows, Splits, TabularDataset

FloatMatrix = NDArray[np.float64]
IntVector = NDArray[np.int64]


@dataclass(frozen=True)
class EncodedDataset:
    """A dataset as the models see it."""

    name: str
    X: FloatMatrix
    y: NDArray[np.int8]
    feature_names: list[str]
    categorical: NDArray[np.bool_]
    categories: dict[str, list[str]]
    positive_label: str
    source: dict[str, Any] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def categorical_indices(self) -> list[int]:
        return [int(i) for i in np.flatnonzero(self.categorical)]

    def content_sha256(self) -> str:
        """Hash of the encoded matrix and labels, independent of where they came from."""
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self.X).tobytes())
        h.update(np.ascontiguousarray(self.y).tobytes())
        h.update(json.dumps(self.feature_names).encode())
        return h.hexdigest()

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "feature_names": self.feature_names,
            "categorical": [bool(c) for c in self.categorical],
            "categories": self.categories,
            "positive_label": self.positive_label,
            "source": self.source,
        }


@dataclass(frozen=True)
class Split:
    """Row ids (positions in the encoded dataset) of each part."""

    train: IntVector
    calibration: IntVector
    test: IntVector
    golden: IntVector


OPENML_API = "https://openml.org/api/v1/json/data/{}"


def fetch(spec: TabularDataset, cache_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download (or read from cache) the pinned OpenML dataset.

    The corpus was built from OpenML's ARFF files through ``fetch_openml``. In December 2026
    OpenML stopped answering on ``api.openml.org``, the host scikit-learn 1.5.2 (pinned to
    KServe's version) is hard-wired to, and its ARFF downloads return "Page Not Found". When
    that path fails, the dataset is read from OpenML's Parquet file instead. The corpus lock
    decides whether the result is the same corpus. For five datasets it is, bit for bit. For
    creditcard-fraud it isn't: the Parquet file keeps full float64 values where the ARFF printed
    16 decimal places (1.5% of cells differ), so the build stops with a lock mismatch instead of
    silently studying different data.
    """
    try:
        bunch = fetch_openml(
            data_id=spec.openml_id,
            as_frame=True,
            data_home=str(cache_dir),
            parser="auto",
        )
    except (ValueError, OSError) as e:  # JSONDecodeError, HTTPError, URLError
        return _fetch_parquet(spec, cache_dir, reason=f"{type(e).__name__}: {e}")
    details = bunch.details  # pyright: ignore[reportAttributeAccessIssue]
    source = {
        "openml_id": spec.openml_id,
        "openml_name": details["name"],
        "openml_version": int(details["version"]),
        "openml_md5": details.get("md5_checksum"),
        "licence": details.get("licence"),
    }
    frame: pd.DataFrame = bunch.frame  # pyright: ignore[reportAttributeAccessIssue]
    return frame, source


def dropped_attributes(description: dict[str, Any]) -> list[str]:
    """Columns fetch_openml leaves out: OpenML's ignore and row-id attributes."""
    names: list[str] = []
    for key in ("ignore_attribute", "row_id_attribute"):
        value = description.get(key)
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, list):
            names.extend(str(v) for v in value)
    return names


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as resp:
            path.write_bytes(resp.read())
    return path


def _fetch_parquet(
    spec: TabularDataset, cache_dir: Path, reason: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    folder = cache_dir / "parquet"
    meta = _download(OPENML_API.format(spec.openml_id), folder / f"{spec.openml_id}.json")
    description = json.loads(meta.read_text())["data_set_description"]
    data = _download(description["parquet_url"], folder / f"{spec.openml_id}.pq")
    frame = pd.read_parquet(data).drop(columns=dropped_attributes(description))
    source = {
        "openml_id": spec.openml_id,
        "openml_name": description["name"],
        "openml_version": int(description["version"]),
        "openml_md5": description.get("md5_checksum"),
        "licence": description.get("licence"),
        "fetched_from": "parquet",
        "fetch_fallback_reason": reason[:200],
    }
    return frame, source


def encode(frame: pd.DataFrame, spec: TabularDataset, source: dict[str, Any]) -> EncodedDataset:
    if spec.target not in frame.columns:
        raise ValueError(f"{spec.name}: target column {spec.target!r} not found")
    target = frame[spec.target].astype(str)
    if spec.positive not in set(target):
        raise ValueError(
            f"{spec.name}: positive label {spec.positive!r} not in {sorted(set(target))}"
        )
    y = (target == spec.positive).to_numpy(dtype=np.int8)

    columns = [c for c in frame.columns if c != spec.target and c not in spec.drop]
    X = np.empty((len(frame), len(columns)), dtype=np.float64)
    categorical = np.zeros(len(columns), dtype=bool)
    categories: dict[str, list[str]] = {}
    for j, col in enumerate(columns):
        s = frame[col]
        if pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype):
            X[:, j] = s.to_numpy(dtype=np.float64, na_value=np.nan)
            continue
        values = s.astype("string")
        vocab = sorted(v for v in values.dropna().unique())
        codes = pd.Categorical(values, categories=vocab).codes.astype(np.float64)
        codes[codes < 0] = np.nan
        X[:, j] = codes
        categorical[j] = True
        categories[str(col)] = [str(v) for v in vocab]

    return EncodedDataset(
        name=spec.name,
        X=X,
        y=y,
        feature_names=[str(c) for c in columns],
        categorical=categorical,
        categories=categories,
        positive_label=spec.positive,
        source=source,
    )


def dataset_seed(seed: int, name: str) -> int:
    """A per-dataset seed that does not change when datasets are added or reordered."""
    return (seed ^ zlib.crc32(name.encode())) & 0x7FFFFFFF


def split(ds: EncodedDataset, splits: Splits, seed: int, golden_rows: GoldenRows) -> Split:
    """Stratified train/calibration/test split, then a uniform golden sample of the test part."""
    s = dataset_seed(seed, ds.name)
    ids = np.arange(ds.n_rows, dtype=np.int64)
    train, rest = train_test_split(ids, train_size=splits.train, stratify=ds.y, random_state=s)
    cal_share = splits.calibration / (splits.calibration + splits.test)
    calibration, test = train_test_split(
        rest, train_size=cal_share, stratify=ds.y[rest], random_state=s
    )
    test = np.sort(test)
    if golden_rows == "all" or golden_rows >= len(test):
        golden = test
    else:
        rng = np.random.default_rng(s)
        golden = np.sort(rng.choice(test, size=golden_rows, replace=False))
    return Split(
        train=np.sort(train),
        calibration=np.sort(calibration),
        test=test,
        golden=golden,
    )


def ids_sha256(ids: IntVector) -> str:
    return hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64).tobytes()).hexdigest()


def golden_frame(ds: EncodedDataset, ids: IntVector) -> pd.DataFrame:
    """The golden set as stored on disk: row id, label, then every feature as float64."""
    frame = pd.DataFrame(ds.X[ids], columns=pd.Index(ds.feature_names))
    frame.insert(0, "label", ds.y[ids])
    frame.insert(0, "row_id", ids)
    return frame


def golden_matrix(frame: pd.DataFrame, feature_names: list[str]) -> FloatMatrix:
    return frame[feature_names].to_numpy(dtype=np.float64)
