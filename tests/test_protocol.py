"""The wire codecs must be exact: whatever the model sees is a decision of the RequestConfig."""

import json

import numpy as np
import pytest

from parity.serving.protocol import (
    RequestConfig,
    decode,
    decode_grpc,
    encode,
    encode_grpc,
    url_path,
)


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


def test_grpc_config_ids_force_native_missing() -> None:
    assert RequestConfig.parse("grpc-fp64", "null", 32).id == "grpc-fp64.native.b32"
    assert RequestConfig.parse("grpc-fp32", "nan", 1).id == "grpc-fp32.native.b1"
    with pytest.raises(ValueError, match="natively"):
        RequestConfig("grpc", "FP64", "null")
    with pytest.raises(ValueError, match="natively"):
        RequestConfig("v2", "FP64", "native")
    with pytest.raises(ValueError, match="no URL path"):
        url_path("grpc", "m")


def test_grpc_fp64_carries_floats_and_nan_bit_for_bit() -> None:
    from parity.serving.proto import grpc_predict_v2_pb2 as pb

    X = _matrix(np.random.default_rng(4), n=8, d=3)
    X[2, 1] = np.nan
    request = encode_grpc(X, RequestConfig.parse("grpc-fp64"), "m")
    again = pb.ModelInferRequest.FromString(request.SerializeToString())
    t = again.inputs[0]
    assert (again.model_name, t.name, t.datatype, list(t.shape)) == ("m", "input-0", "FP64", [8, 3])
    got = np.asarray(t.contents.fp64_contents, dtype=np.float64).reshape(8, 3)
    assert got.tobytes() == X.tobytes()  # NaN payload and -0.0 included


def test_grpc_fp32_sends_exactly_the_float32_rounding() -> None:
    X = _matrix(np.random.default_rng(5), n=8, d=3)
    X = X[np.all(np.abs(X) < 1e30, axis=1)]
    t = encode_grpc(X, RequestConfig.parse("grpc-fp32"), "m").inputs[0]
    got = np.asarray(t.contents.fp32_contents, dtype=np.float32).reshape(list(t.shape))
    assert got.tobytes() == X.astype(np.float32).tobytes()


def test_decode_grpc_typed_and_raw_outputs() -> None:
    from parity.serving.proto import grpc_predict_v2_pb2 as pb

    probs = np.array([[0.25, 0.75], [0.6, 0.4]])
    typed = pb.ModelInferResponse(model_name="m")
    out = typed.outputs.add(name="o", datatype="FP64", shape=[2, 2])
    out.contents.fp64_contents.extend(probs.reshape(-1).tolist())
    assert decode_grpc(typed, 2).values.tolist() == probs.tolist()

    raw = pb.ModelInferResponse(model_name="m")
    raw.outputs.add(name="o", datatype="FP32", shape=[2])
    raw.raw_output_contents.append(np.array([0.1, 0.9], dtype=np.float32).tobytes())
    decoded = decode_grpc(raw, 2)
    assert decoded.datatype == "FP32"
    assert decoded.values[:, 0].tolist() == np.array([0.1, 0.9], dtype=np.float32).tolist()

    labels = pb.ModelInferResponse(model_name="m")
    lab = labels.outputs.add(name="o", datatype="INT64", shape=[3])
    lab.contents.int64_contents.extend([0, 1, 1])
    assert decode_grpc(labels, 3).values[:, 0].tolist() == [0.0, 1.0, 1.0]


def test_v2_can_ask_for_named_outputs() -> None:
    body = json.loads(encode(np.zeros((1, 2)), RequestConfig("v2"), ("predict_proba",)))
    assert body["outputs"] == [{"name": "predict_proba"}]
    assert "outputs" not in json.loads(encode(np.zeros((1, 2)), RequestConfig("v2")))
    with pytest.raises(ValueError, match="V1 cannot"):
        encode(np.zeros((1, 2)), RequestConfig("v1"), ("predict_proba",))


def test_text_pairs_are_joined_with_the_separator_token() -> None:
    from parity.serving.protocol import decode_text, encode_text, text_instances

    texts = text_instances([("a premise", "a hypothesis"), ("one sentence",)])
    assert texts == ["a premise [SEP] a hypothesis", "one sentence"]
    assert json.loads(encode_text(texts, RequestConfig("v1")))["instances"] == texts
    labels = decode_text(b'{"predictions":[1,0]}', 2)
    assert labels.values.tolist() == [[1.0], [0.0]]
    probs = decode_text(b'{"predictions":[{"0":0.9994,"1":0.0002,"2":0.0004}]}', 1)
    assert probs.values.tolist() == [[0.9994, 0.0002, 0.0004]]
    with pytest.raises(ValueError, match="over V1"):
        encode_text(texts, RequestConfig("v2"))
