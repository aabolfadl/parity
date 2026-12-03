"""Replay a golden set through a served model, one batch per request.

Nothing here knows about containers: an Endpoint is a base URL and a model name, so the same
client replays against a container on the laptop or an InferenceService behind Istio.

A batch the server rejects is not an exception. Its rows are recorded as failed, with the
HTTP status and the server's message, and the replay carries on, because "the server refused
this input" is itself a result (a missing value written as ``NaN`` is refused by V1, for
example). gRPC failures are recorded in the same status column as ``1000 + code`` (1003 is
INVALID_ARGUMENT, 1014 UNAVAILABLE), so one table covers both transports.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests
from numpy.typing import NDArray

from parity.serving.protocol import (
    Decoded,
    RequestConfig,
    decode,
    decode_grpc,
    decode_text,
    encode,
    encode_grpc,
    encode_text,
    url_path,
)

JSON = {"content-type": "application/json"}
GRPC_OK = 200  # recorded like HTTP's 200, so "ok" means the same thing for both transports
GRPC_ERROR_BASE = 1000
GRPC_MAX_MESSAGE = 64 * 1024 * 1024


@dataclass(frozen=True)
class Endpoint:
    """Where a model answers. ``headers`` go with every REST request and as gRPC metadata
    (an InferenceService behind an ingress needs a Host and, on Charmed Kubeflow, a token)."""

    base_url: str
    model_name: str
    grpc_target: str | None = None  # host:port
    headers: tuple[tuple[str, str], ...] = ()

    def url(self, config: RequestConfig) -> str:
        return self.base_url.rstrip("/") + url_path(config.protocol, self.model_name)


@dataclass(frozen=True)
class BatchOutcome:
    start: int
    stop: int
    status: int  # HTTP status; 0 when no response arrived
    latency_s: float
    request_bytes: int
    error: str | None


@dataclass
class Replay:
    outputs: NDArray[np.float64]  # (rows, outputs per row); NaN where the batch failed
    ok: NDArray[np.bool_]
    status: NDArray[np.int16]
    batches: list[BatchOutcome]
    output_datatypes: list[str]

    def summary(self) -> dict[str, Any]:
        latencies = [b.latency_s for b in self.batches if b.status == 200]
        failures = Counter(b.status for b in self.batches if b.error is not None)
        first_error: dict[str, str] = {}
        for b in self.batches:
            if b.error is not None:
                first_error.setdefault(str(b.status), b.error)
        return {
            "rows": len(self.ok),
            "rows_ok": int(self.ok.sum()),
            "batches": len(self.batches),
            "failed_batches": {str(k): v for k, v in sorted(failures.items())},
            "first_error": first_error,
            "outputs_per_row": int(self.outputs.shape[1]),
            "output_datatypes": self.output_datatypes,
            "request_bytes": sum(b.request_bytes for b in self.batches),
            "latency_ms": {
                "mean": round(1000 * statistics.fmean(latencies), 3) if latencies else None,
                "p50": round(1000 * statistics.median(latencies), 3) if latencies else None,
                "max": round(1000 * max(latencies), 3) if latencies else None,
            },
        }


# One batch in, (status, decoded output or None, error or None, request bytes) out.
Sender = Callable[[NDArray[np.float64]], tuple[int, Decoded | None, str | None, int]]


def _rest_sender(
    session: requests.Session,
    endpoint: Endpoint,
    config: RequestConfig,
    timeout: float,
    outputs: tuple[str, ...] = (),
) -> Sender:
    url = endpoint.url(config)
    headers = {**JSON, **dict(endpoint.headers)}

    def send(batch: NDArray[np.float64]) -> tuple[int, Decoded | None, str | None, int]:
        body = encode(batch, config, outputs)
        try:
            resp = session.post(url, data=body, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            return 0, None, f"{type(e).__name__}: {e}"[:500], len(body)
        if resp.status_code != 200:
            return resp.status_code, None, resp.text[:500], len(body)
        try:
            return 200, decode(resp.content, config.protocol, len(batch)), None, len(body)
        except ValueError as e:  # a 200 whose body is not what the protocol promises
            return 200, None, f"undecodable response: {e}"[:500], len(body)

    return send


def _grpc_sender(endpoint: Endpoint, config: RequestConfig, timeout: float) -> Sender:
    import grpc

    from parity.serving.proto import grpc_predict_v2_pb2_grpc as pb_grpc

    if endpoint.grpc_target is None:
        raise ValueError("this endpoint has no gRPC target")
    channel = grpc.insecure_channel(
        endpoint.grpc_target,
        options=[
            ("grpc.max_send_message_length", GRPC_MAX_MESSAGE),
            ("grpc.max_receive_message_length", GRPC_MAX_MESSAGE),
        ],
    )
    stub = pb_grpc.GRPCInferenceServiceStub(channel)
    metadata = tuple((k.lower(), v) for k, v in endpoint.headers)

    def send(batch: NDArray[np.float64]) -> tuple[int, Decoded | None, str | None, int]:
        request = encode_grpc(batch, config, endpoint.model_name)
        size = request.ByteSize()
        try:
            response = stub.ModelInfer(request, timeout=timeout, metadata=metadata or None)
        except grpc.RpcError as e:
            code = e.code()  # pyright: ignore[reportAttributeAccessIssue]
            detail = e.details()  # pyright: ignore[reportAttributeAccessIssue]
            return GRPC_ERROR_BASE + code.value[0], None, f"{code.name}: {detail}"[:500], size
        try:
            return GRPC_OK, decode_grpc(response, len(batch)), None, size
        except ValueError as e:
            return GRPC_OK, None, f"undecodable response: {e}"[:500], size

    return send


def replay_text(
    session: requests.Session,
    endpoint: Endpoint,
    texts: list[str],
    config: RequestConfig,
    timeout: float = 300,
) -> Replay:
    """The text classifiers: one V1 request per batch of sentences (or joined pairs)."""
    url = endpoint.url(config)
    headers = {**JSON, **dict(endpoint.headers)}

    def send(batch: list[str]) -> tuple[int, Decoded | None, str | None, int]:
        body = encode_text(batch, config)
        try:
            resp = session.post(url, data=body, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            return 0, None, f"{type(e).__name__}: {e}"[:500], len(body)
        if resp.status_code != 200:
            return resp.status_code, None, resp.text[:500], len(body)
        try:
            return 200, decode_text(resp.content, len(batch)), None, len(body)
        except (ValueError, KeyError) as e:
            return 200, None, f"undecodable response: {e}"[:500], len(body)

    return _loop(texts, config.batch_size, send)


def _loop(rows: Any, batch_size: int, send: Callable[[Any], Any]) -> Replay:
    n = len(rows)
    outputs: NDArray[np.float64] | None = None
    ok = np.zeros(n, dtype=bool)
    status = np.zeros(n, dtype=np.int16)
    batches: list[BatchOutcome] = []
    datatypes: list[str] = []
    for start in range(0, n, batch_size):
        stop = min(n, start + batch_size)
        t0 = time.perf_counter()
        code, decoded, error, size = send(rows[start:stop])
        latency = time.perf_counter() - t0
        if decoded is not None:
            if outputs is None:
                outputs = np.full((n, decoded.values.shape[1]), np.nan)
            if decoded.values.shape[1] != outputs.shape[1]:
                error = (
                    f"outputs per row changed from {outputs.shape[1]} to {decoded.values.shape[1]}"
                )
            else:
                outputs[start:stop] = decoded.values
                ok[start:stop] = True
                if decoded.datatype is not None and decoded.datatype not in datatypes:
                    datatypes.append(decoded.datatype)
        status[start:stop] = code
        batches.append(BatchOutcome(start, stop, code, latency, size, error))
    if outputs is None:
        outputs = np.full((n, 1), np.nan)
    return Replay(outputs, ok, status, batches, datatypes)


def replay(
    session: requests.Session,
    endpoint: Endpoint,
    X: NDArray[np.float64],
    config: RequestConfig,
    timeout: float = 120,
    request_outputs: tuple[str, ...] = (),
) -> Replay:
    if request_outputs and config.protocol != "v2":
        raise ValueError("named outputs are a V2 REST feature here")
    send = (
        _grpc_sender(endpoint, config, timeout)
        if config.protocol == "grpc"
        else _rest_sender(session, endpoint, config, timeout, request_outputs)
    )
    return _loop(X, config.batch_size, send)
