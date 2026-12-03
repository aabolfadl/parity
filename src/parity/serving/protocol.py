"""Encode a feature matrix as a KServe REST request, and decode the response.

  V1  POST /v1/models/<name>:predict   {"instances": [[...], ...]}
      -> {"predictions": [...]}
  V2  POST /v2/models/<name>/infer     (the Open Inference Protocol)
      {"inputs": [{"name": "input-0", "shape": [n, d], "datatype": "FP64", "data": [...]}]}
      -> {"outputs": [{"name": "output-0", "shape": [...], "datatype": "...", "data": [...]}]}

Two encoding choices change what the model sees, so they are explicit factors, never defaults
buried in a client library:

datatype (V2 only)
    FP64 sends the float64 matrix as it is. FP32 declares the tensor FP32 and sends float32
    values, as a client using ``InferInput.set_data_from_numpy(X.astype(np.float32))`` does.
    KServe decodes either with ``np.array(data, dtype=<datatype>)``, so FP32 rounds every
    feature to float32 before the model sees it. V1 has no datatype: KServe builds
    ``np.array(instances)`` and numpy infers float64 from JSON numbers.

missing
    Standard JSON has no NaN. ``null`` writes a missing value as null, which is what
    JavaScript's ``JSON.stringify``, pandas' ``to_json`` and orjson all produce. ``nan`` writes
    the bare token ``NaN``, which Python's ``json`` module emits by default but which is not
    JSON. KServe 0.17 parses V1 bodies with orjson (strict) and V2 bodies with FastAPI's
    parser (accepts ``NaN``), so the choice decides whether a request is accepted at all. A
    ``null`` also changes the array KServe builds for V1: one ``None`` makes
    ``np.array(instances)`` an ``object`` array, and each library converts that differently.

gRPC (the Open Inference Protocol's gRPC binding, ``inference.GRPCInferenceService``) carries
tensors as typed repeated fields (``fp64_contents``, ``fp32_contents``), so a missing value travels
as an IEEE NaN, exactly, with no encoding choice to make: its ``missing`` level is ``native``.
KServe's model servers listen for it on port 8081 by default; MLServer on the port its
``MLSERVER_GRPC_PORT`` names.

Floats are written with Python's ``repr`` (the shortest string that round-trips), so a float64
arrives at the server bit for bit. Responses are parsed with the standard library, which
round-trips too. KServe writes V1 responses with orjson and V2 responses with the standard
library, both shortest-round-trip, so the transport itself loses nothing in either direction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Protocol = Literal["v1", "v2", "grpc"]
Datatype = Literal["FP64", "FP32"]
Missing = Literal["null", "nan", "native"]

WIRES: dict[str, tuple[Protocol, Datatype]] = {
    "v1": ("v1", "FP64"),
    "v2-fp64": ("v2", "FP64"),
    "v2-fp32": ("v2", "FP32"),
    "grpc-fp64": ("grpc", "FP64"),
    "grpc-fp32": ("grpc", "FP32"),
}

_NP_DTYPES: dict[str, Any] = {
    "FP64": np.float64,
    "FP32": np.float32,
    "FP16": np.float16,
    "INT64": np.int64,
    "INT32": np.int32,
    "INT8": np.int8,
    "BOOL": np.bool_,
}


@dataclass(frozen=True)
class RequestConfig:
    """How the golden set travels to the server: protocol, tensor datatype, NaN, batch size."""

    protocol: Protocol
    datatype: Datatype = "FP64"
    missing: Missing = "null"
    batch_size: int = 32

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.protocol == "v1" and self.datatype != "FP64":
            raise ValueError("V1 has no datatype: the server always builds float64")
        if (self.protocol == "grpc") != (self.missing == "native"):
            raise ValueError("gRPC carries NaN natively (missing='native'); REST needs null or nan")

    @property
    def wire(self) -> str:
        """``v1``, ``v2-fp64``, ``v2-fp32``, ``grpc-fp64`` or ``grpc-fp32``."""
        return "v1" if self.protocol == "v1" else f"{self.protocol}-{self.datatype.lower()}"

    @property
    def id(self) -> str:
        return f"{self.wire}.{self.missing}.b{self.batch_size}"

    @classmethod
    def parse(cls, wire: str, missing: str = "null", batch_size: int = 32) -> RequestConfig:
        if wire not in WIRES:
            raise ValueError(f"unknown wire format {wire!r}; known: {', '.join(WIRES)}")
        protocol, datatype = WIRES[wire]
        if protocol == "grpc":
            missing = "native"  # the only way gRPC can carry a missing value
        elif missing not in ("null", "nan"):
            raise ValueError(f"unknown missing-value encoding {missing!r}")
        return cls(protocol, datatype, missing, batch_size)  # pyright: ignore[reportArgumentType]


def url_path(protocol: Protocol, model_name: str) -> str:
    if protocol == "grpc":
        raise ValueError("gRPC has no URL path")
    if protocol == "v1":
        return f"/v1/models/{model_name}:predict"
    return f"/v2/models/{model_name}/infer"


def _jsonable(x: NDArray[Any], missing: Missing) -> list[Any]:
    if missing == "nan" or x.dtype.kind != "f" or not np.isnan(x).any():
        return x.tolist()
    obj = x.astype(object)
    obj[np.isnan(x)] = None
    return obj.tolist()


def encode(X: NDArray[np.float64], config: RequestConfig, outputs: tuple[str, ...] = ()) -> bytes:
    """The request body for one batch of rows. ``outputs`` names the V2 outputs to ask for:
    MLServer's scikit-learn and XGBoost runtimes return ``predict`` unless a request asks for
    ``predict_proba``."""
    if X.ndim != 2:
        raise ValueError("X must be a 2-D matrix of rows")
    if config.protocol == "grpc":
        raise ValueError("use encode_grpc for gRPC")
    if config.protocol == "v1":
        if outputs:
            raise ValueError("V1 cannot ask for named outputs")
        payload: dict[str, Any] = {"instances": _jsonable(X, config.missing)}
    else:
        data = X.astype(np.float32) if config.datatype == "FP32" else X
        payload = {
            "inputs": [
                {
                    "name": "input-0",
                    "shape": list(X.shape),
                    "datatype": config.datatype,
                    "data": _jsonable(data.reshape(-1), config.missing),
                }
            ]
        }
        if outputs:
            payload["outputs"] = [{"name": name} for name in outputs]
    text = json.dumps(payload, allow_nan=config.missing == "nan", separators=(",", ":"))
    return text.encode()


@dataclass(frozen=True)
class Decoded:
    """A response as a float64 matrix (one row per instance), plus what the server declared."""

    values: NDArray[np.float64]
    datatype: str | None  # V2's declared output datatype; None for V1, which has none


def _check_exact(raw: NDArray[np.float64], datatype: str) -> None:
    np_dtype = _NP_DTYPES.get(datatype)
    # Values are held as float64; a declared narrower type must hold them exactly.
    if np_dtype is not None and not np.array_equal(
        raw.astype(np_dtype).astype(np.float64), raw, equal_nan=True
    ):
        raise ValueError(f"output values are not exact {datatype}")


def _rows(raw: NDArray[np.float64], n_rows: int) -> NDArray[np.float64]:
    if n_rows < 1 or raw.size == 0 or raw.size % n_rows:
        raise ValueError(f"expected {n_rows} rows in the response, got shape {raw.shape}")
    return raw.reshape(n_rows, -1)


def encode_grpc(X: NDArray[np.float64], config: RequestConfig, model_name: str) -> Any:
    """A ``ModelInferRequest`` for one batch of rows (typed contents, NaN carried natively)."""
    from parity.serving.proto import grpc_predict_v2_pb2 as pb

    if config.protocol != "grpc":
        raise ValueError("encode_grpc needs a gRPC RequestConfig")
    request = pb.ModelInferRequest(model_name=model_name)
    tensor = request.inputs.add(name="input-0", datatype=config.datatype, shape=list(X.shape))
    flat = X.reshape(-1)
    if config.datatype == "FP32":
        tensor.contents.fp32_contents.extend(flat.astype(np.float32).tolist())
    else:
        tensor.contents.fp64_contents.extend(flat.tolist())
    return request


_GRPC_FIELDS = {
    "FP64": "fp64_contents",
    "FP32": "fp32_contents",
    "INT64": "int64_contents",
    "INT32": "int_contents",
    "INT16": "int_contents",
    "INT8": "int_contents",
    "UINT64": "uint64_contents",
    "UINT32": "uint_contents",
    "BOOL": "bool_contents",
}
_GRPC_RAW = {
    "FP64": np.float64,
    "FP32": np.float32,
    "INT64": np.int64,
    "INT32": np.int32,
    "INT16": np.int16,
    "INT8": np.int8,
    "UINT8": np.uint8,
    "BOOL": np.bool_,
}


def decode_grpc(response: Any, n_rows: int) -> Decoded:
    """The first output of a ``ModelInferResponse``, from typed contents or raw bytes."""
    out = response.outputs[0]
    datatype = str(out.datatype)
    if response.raw_output_contents:
        if datatype not in _GRPC_RAW:
            raise ValueError(f"cannot decode raw {datatype} output")
        raw = np.frombuffer(response.raw_output_contents[0], dtype=_GRPC_RAW[datatype])
        raw = raw.astype(np.float64)
    else:
        if datatype not in _GRPC_FIELDS:
            raise ValueError(f"cannot decode {datatype} output")
        raw = np.asarray(getattr(out.contents, _GRPC_FIELDS[datatype]), dtype=np.float64)
    _check_exact(raw, datatype)
    return Decoded(values=_rows(raw.reshape(list(out.shape)), n_rows), datatype=datatype)


def decode(body: bytes, protocol: Protocol, n_rows: int) -> Decoded:
    doc = json.loads(body)
    if protocol == "v1":
        raw = np.asarray(doc["predictions"], dtype=np.float64)
        datatype = None
    else:
        out = doc["outputs"][0]
        datatype = str(out["datatype"])
        raw = np.asarray(out["data"], dtype=np.float64).reshape(out["shape"])
        _check_exact(raw, datatype)
    return Decoded(values=_rows(raw, n_rows), datatype=datatype)


# ---------------------------------------------------------------------------- text

# huggingfaceserver (KServe 0.17) takes no sentence pairs: V1 lists or dicts of two strings are
# refused (HTTP 500), and a V2 BYTES tensor of shape [n, 2] is flattened into 2n separate
# sentences. A pair therefore travels as one string with the tokenizer's separator token
# between the two sentences.
PAIR_SEPARATOR = " [SEP] "


def text_instances(rows: list[tuple[str, ...]]) -> list[str]:
    return [PAIR_SEPARATOR.join(r) for r in rows]  # a single sentence joins to itself


def encode_text(texts: list[str], config: RequestConfig) -> bytes:
    if config.protocol != "v1":
        raise ValueError("text is replayed over V1 (V2 BYTES answers are stringified dicts)")
    return json.dumps({"instances": texts}, separators=(",", ":")).encode()


def decode_text(body: bytes, n_rows: int) -> Decoded:
    """V1 predictions: a class index per row, or one {class index: value} dict per row
    (--return_probabilities, --return_raw_logits), as a float64 matrix in class order."""
    predictions = json.loads(body)["predictions"]
    if len(predictions) != n_rows:
        raise ValueError(f"expected {n_rows} predictions, got {len(predictions)}")
    if predictions and isinstance(predictions[0], dict):
        k = len(predictions[0])
        values = np.array(
            [[float(p[str(j)]) for j in range(k)] for p in predictions], dtype=np.float64
        )
    else:
        values = np.asarray(predictions, dtype=np.float64).reshape(n_rows, 1)
    return Decoded(values=values, datatype=None)
