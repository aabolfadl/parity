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

Protocol = Literal["v1", "v2"]
Datatype = Literal["FP64", "FP32"]
Missing = Literal["null", "nan"]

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

    @property
    def wire(self) -> str:
        """``v1``, ``v2-fp64`` or ``v2-fp32``."""
        return "v1" if self.protocol == "v1" else f"v2-{self.datatype.lower()}"

    @property
    def id(self) -> str:
        return f"{self.wire}.{self.missing}.b{self.batch_size}"

    @classmethod
    def parse(cls, wire: str, missing: str = "null", batch_size: int = 32) -> RequestConfig:
        wires: dict[str, tuple[Protocol, Datatype]] = {
            "v1": ("v1", "FP64"),
            "v2-fp64": ("v2", "FP64"),
            "v2-fp32": ("v2", "FP32"),
        }
        if wire not in wires:
            raise ValueError(f"unknown wire format {wire!r}; known: {', '.join(wires)}")
        if missing not in ("null", "nan"):
            raise ValueError(f"unknown missing-value encoding {missing!r}")
        protocol, datatype = wires[wire]
        return cls(protocol, datatype, missing, batch_size)  # pyright: ignore[reportArgumentType]


def url_path(protocol: Protocol, model_name: str) -> str:
    if protocol == "v1":
        return f"/v1/models/{model_name}:predict"
    return f"/v2/models/{model_name}/infer"


def _jsonable(x: NDArray[Any], missing: Missing) -> list[Any]:
    if missing == "nan" or x.dtype.kind != "f" or not np.isnan(x).any():
        return x.tolist()
    obj = x.astype(object)
    obj[np.isnan(x)] = None
    return obj.tolist()


def encode(X: NDArray[np.float64], config: RequestConfig) -> bytes:
    """The request body for one batch of rows."""
    if X.ndim != 2:
        raise ValueError("X must be a 2-D matrix of rows")
    if config.protocol == "v1":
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
    text = json.dumps(payload, allow_nan=config.missing == "nan", separators=(",", ":"))
    return text.encode()


@dataclass(frozen=True)
class Decoded:
    """A response as a float64 matrix (one row per instance), plus what the server declared."""

    values: NDArray[np.float64]
    datatype: str | None  # V2's declared output datatype; None for V1, which has none


def decode(body: bytes, protocol: Protocol, n_rows: int) -> Decoded:
    doc = json.loads(body)
    if protocol == "v1":
        raw = np.asarray(doc["predictions"], dtype=np.float64)
        datatype = None
    else:
        out = doc["outputs"][0]
        datatype = str(out["datatype"])
        raw = np.asarray(out["data"], dtype=np.float64).reshape(out["shape"])
        np_dtype = _NP_DTYPES.get(datatype)
        # Values are parsed as float64; a declared narrower type must hold them exactly.
        if np_dtype is not None and not np.array_equal(
            raw.astype(np_dtype).astype(np.float64), raw, equal_nan=True
        ):
            raise ValueError(f"output values are not exact {datatype}")
    if n_rows < 1 or raw.size == 0 or raw.size % n_rows:
        raise ValueError(f"expected {n_rows} rows in the response, got shape {raw.shape}")
    return Decoded(values=raw.reshape(n_rows, -1), datatype=datatype)
