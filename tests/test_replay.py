"""The replay client against a fake KServe server: batching, decoding and refused batches."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import numpy as np
import pytest
import requests

from parity.serving.protocol import RequestConfig
from parity.serving.replay import Endpoint, replay


class FakeKServe(BaseHTTPRequestHandler):
    """Scores each row as sigmoid(sum); refuses V1 bodies that orjson would reject (NaN)."""

    seen_batches: ClassVar[list[int]] = []

    def log_message(self, format: str, *args: Any) -> None:  # keep pytest output quiet
        pass

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["content-length"]))
        if self.path.endswith(":predict"):
            if b"NaN" in body:
                self._reply(400, {"error": "Unrecognized request format"})
                return
            X = np.array(json.loads(body)["instances"], dtype=np.float64)
            self.seen_batches.append(len(X))
            self._reply(200, {"predictions": (1 / (1 + np.exp(-np.nansum(X, axis=1)))).tolist()})
        else:
            inp = json.loads(body)["inputs"][0]
            X = np.array(inp["data"], dtype=np.float64).reshape(inp["shape"])
            self.seen_batches.append(len(X))
            p = 1 / (1 + np.exp(-np.nansum(X, axis=1)))
            out = np.stack([1 - p, p], axis=1)
            self._reply(
                200,
                {"outputs": [{"name": "o", "shape": list(out.shape), "datatype": "FP64",
                              "data": out.reshape(-1).tolist()}]},
            )  # fmt: skip

    def _reply(self, code: int, doc: dict) -> None:
        payload = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def endpoint() -> Iterator[Endpoint]:
    FakeKServe.seen_batches = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeKServe)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield Endpoint(f"http://127.0.0.1:{server.server_address[1]}", "m")
    server.shutdown()


def _X(n: int = 70) -> np.ndarray:
    return np.random.default_rng(3).normal(size=(n, 4))


def test_v1_batches_and_scores(endpoint: Endpoint) -> None:
    X = _X()
    r = replay(requests.Session(), endpoint, X, RequestConfig("v1", batch_size=32))
    assert FakeKServe.seen_batches == [32, 32, 6]
    assert r.ok.all()
    assert (r.status == 200).all()
    np.testing.assert_array_equal(r.outputs[:, 0], 1 / (1 + np.exp(-X.sum(axis=1))))
    s = r.summary()
    assert s["rows_ok"] == 70
    assert s["batches"] == 3
    assert s["failed_batches"] == {}
    assert s["outputs_per_row"] == 1


def test_v2_returns_one_column_per_class(endpoint: Endpoint) -> None:
    r = replay(requests.Session(), endpoint, _X(10), RequestConfig("v2", batch_size=4))
    assert r.outputs.shape == (10, 2)
    assert r.output_datatypes == ["FP64"]


def test_refused_batches_are_recorded_not_raised(endpoint: Endpoint) -> None:
    X = _X(64)
    X[40, 1] = np.nan  # only the second batch of 32 contains a missing value
    r = replay(requests.Session(), endpoint, X, RequestConfig("v1", missing="nan"))
    assert r.ok[:32].all()
    assert not r.ok[32:].any()
    assert (r.status[32:] == 400).all()
    assert np.isnan(r.outputs[32:]).all()
    s = r.summary()
    assert s["failed_batches"] == {"400": 1}
    assert "Unrecognized" in s["first_error"]["400"]


def test_null_encoding_is_accepted(endpoint: Endpoint) -> None:
    X = _X(8)
    X[2, 0] = np.nan
    r = replay(requests.Session(), endpoint, X, RequestConfig("v1", missing="null"))
    assert r.ok.all()


def test_unreachable_server_is_status_zero() -> None:
    dead = Endpoint("http://127.0.0.1:9", "m")
    r = replay(requests.Session(), dead, _X(5), RequestConfig("v1"), timeout=2)
    assert not r.ok.any()
    assert (r.status == 0).all()
    assert r.summary()["failed_batches"] == {"0": 1}
