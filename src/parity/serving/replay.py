"""Replay a golden set through a served model, one batch per request.

Nothing here knows about containers: an Endpoint is a base URL and a model name, so the same
client replays against a container on the laptop or an InferenceService behind Istio.

A batch the server rejects is not an exception. Its rows are recorded as failed, with the
HTTP status and the server's message, and the replay carries on, because "the server refused
this input" is itself a result (a missing value written as ``NaN`` is refused by V1, for
example).
"""

from __future__ import annotations

import statistics
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import requests
from numpy.typing import NDArray

from parity.serving.protocol import RequestConfig, decode, encode, url_path

JSON = {"content-type": "application/json"}


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model_name: str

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


def replay(
    session: requests.Session,
    endpoint: Endpoint,
    X: NDArray[np.float64],
    config: RequestConfig,
    timeout: float = 120,
) -> Replay:
    n = len(X)
    url = endpoint.url(config)
    outputs: NDArray[np.float64] | None = None
    ok = np.zeros(n, dtype=bool)
    status = np.zeros(n, dtype=np.int16)
    batches: list[BatchOutcome] = []
    datatypes: list[str] = []

    for start in range(0, n, config.batch_size):
        stop = min(n, start + config.batch_size)
        body = encode(X[start:stop], config)
        code, error = 0, None
        t0 = time.perf_counter()
        try:
            resp = session.post(url, data=body, headers=JSON, timeout=timeout)
            latency = time.perf_counter() - t0
            code = resp.status_code
            if code != 200:
                error = resp.text[:500]
            else:
                decoded = decode(resp.content, config.protocol, stop - start)
                if outputs is None:
                    outputs = np.full((n, decoded.values.shape[1]), np.nan)
                if decoded.values.shape[1] != outputs.shape[1]:
                    raise ValueError(
                        f"outputs per row changed from {outputs.shape[1]} "
                        f"to {decoded.values.shape[1]}"
                    )
                outputs[start:stop] = decoded.values
                ok[start:stop] = True
                if decoded.datatype is not None and decoded.datatype not in datatypes:
                    datatypes.append(decoded.datatype)
        except requests.RequestException as e:
            latency = time.perf_counter() - t0
            error = f"{type(e).__name__}: {e}"[:500]
        except ValueError as e:  # a 200 whose body is not what the protocol promises
            latency = time.perf_counter() - t0
            error = f"undecodable response: {e}"[:500]
            ok[start:stop] = False
        status[start:stop] = code
        batches.append(BatchOutcome(start, stop, code, latency, len(body), error))

    if outputs is None:
        outputs = np.full((n, 1), np.nan)
    return Replay(outputs, ok, status, batches, datatypes)
