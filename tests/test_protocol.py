"""The wire codecs must be exact: whatever the model sees is a decision of the RequestConfig."""

import json

import numpy as np
import pytest

from parity.serving.protocol import RequestConfig, decode, encode, url_path


def _matrix(rng: np.random.Generator, n: int = 64, d: int = 7) -> np.ndarray:
    # Full-mantissa floats, tiny and huge magnitudes, negative zero, integers.
    X = rng.normal(size=(n, d)) * 10.0 ** rng.integers(-30, 30, size=(n, d))
    X[0, 0] = -0.0
    X[1, :] = np.round(X[1, :])
    return X


def test_v1_float64_round_trips_bit_for_bit() -> None:
    X = _matrix(np.random.default_rng(0))
    body = json.loads(encode(X, RequestConfig("v1")))
    got = np.asarray(body["instances"], dtype=np.float64)
    assert got.tobytes() == X.tobytes()


def test_v2_fp64_round_trips_and_carries_shape() -> None:
    X = _matrix(np.random.default_rng(1))
    inp = json.loads(encode(X, RequestConfig("v2", "FP64")))["inputs"][0]
    assert inp["shape"] == [64, 7]
    assert inp["datatype"] == "FP64"
    got = np.asarray(inp["data"], dtype=np.float64).reshape(inp["shape"])
    assert got.tobytes() == X.tobytes()


def test_v2_fp32_sends_exactly_the_float32_rounding() -> None:
    X = _matrix(np.random.default_rng(2))
    X = X[np.all(np.abs(X) < 1e30, axis=1)]  # stay inside float32's range
    inp = json.loads(encode(X, RequestConfig("v2", "FP32")))["inputs"][0]
    # What KServe does on arrival: np.array(data, dtype=float32).
    got = np.array(inp["data"], dtype=np.float32).reshape(inp["shape"])
    assert got.tobytes() == X.astype(np.float32).tobytes()


def test_missing_values_as_null_are_valid_json() -> None:
    X = np.array([[1.5, np.nan], [np.nan, 2.0]])
    text = encode(X, RequestConfig("v1", missing="null")).decode()
    assert "NaN" not in text
    assert json.loads(text)["instances"] == [[1.5, None], [None, 2.0]]
    inp = json.loads(encode(X, RequestConfig("v2", missing="null")))["inputs"][0]
    assert inp["data"] == [1.5, None, None, 2.0]


def test_missing_values_as_nan_token() -> None:
    X = np.array([[1.5, np.nan]])
    text = encode(X, RequestConfig("v1", missing="nan")).decode()
    assert text == '{"instances":[[1.5,NaN]]}'


def test_config_ids_and_parse() -> None:
    assert RequestConfig("v1").id == "v1.null.b32"
    assert RequestConfig("v2", "FP32", "nan", 1).id == "v2-fp32.nan.b1"
    assert RequestConfig.parse("v2-fp64", "null", 8) == RequestConfig("v2", "FP64", "null", 8)
    with pytest.raises(ValueError, match="V1 has no datatype"):
        RequestConfig("v1", "FP32")
    with pytest.raises(ValueError, match="unknown wire"):
        RequestConfig.parse("v3")


def test_url_paths() -> None:
    assert url_path("v1", "m") == "/v1/models/m:predict"
    assert url_path("v2", "m") == "/v2/models/m/infer"


def test_decode_v1_labels_and_probabilities() -> None:
    labels = decode(b'{"predictions":[0,1,1]}', "v1", 3)
    assert labels.values.shape == (3, 1)
    assert labels.datatype is None
    proba = decode(b'{"predictions":[[0.25,0.75],[0.5,0.5]]}', "v1", 2)
    assert proba.values.tolist() == [[0.25, 0.75], [0.5, 0.5]]


def test_decode_v2_checks_declared_datatype() -> None:
    p32 = float(np.float32(0.1))
    body = json.dumps(
        {"outputs": [{"name": "o", "shape": [2], "datatype": "FP32", "data": [p32, 0.5]}]}
    ).encode()
    out = decode(body, "v2", 2)
    assert out.datatype == "FP32"
    assert out.values[:, 0].tolist() == [p32, 0.5]
    bad = body.replace(str(p32).encode(), b"0.1")
    with pytest.raises(ValueError, match="not exact FP32"):
        decode(bad, "v2", 2)


def test_decode_rejects_wrong_row_count() -> None:
    with pytest.raises(ValueError, match="expected 2 rows"):
        decode(b'{"predictions":[0,1,1]}', "v1", 2)
