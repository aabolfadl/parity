"""Serving paths: every way a model's answer can reach a client, and the id that names each.

    <deployment>.<server>.<source>.<method>.<wire>.<missing>.b<batch>
    container.kserve.upstream.proba.v1.null.b32
    isvc.mlserver-mlflow.upstream.predict.v2-fp64.null.b32

deployment  ``container``: the image run with Docker the way the ServingRuntime runs the pod;
            ``isvc``: an InferenceService on Charmed Kubeflow (storage initializer, Knative,
            Istio's local gateway)
server      ``kserve``: the model format's own KServe server (sklearnserver, xgbserver,
            lgbserver, huggingfaceserver); ``mlserver``: MLServer with the native format;
            ``mlserver-mlflow``: MLServer loading the MLflow model (``modelFormat: mlflow``,
            the only runtime Charmed Kubeflow offers for that format)
source      ``upstream``: KServe's (or Seldon's) image; ``rock``: Canonical's rebuild that
            kserve-operators main deploys; ``rock-stable``: the rebuild the 0.17/stable charm
            (Charmed Kubeflow 1.11) deploys
method      what the server is asked to return: ``predict``/``label`` (a class), ``proba`` (one
            probability per class), ``native`` (the booster's own output, P(positive)),
            ``logits`` (a transformer's raw scores)

A run that replays only the first N golden rows (``parity serve --rows N``, for slow sweeps such
as batch size 1) ends in ``.rN``, so it can never overwrite a full run of the same path.

The week-2 ids had only the last five parts; ``parse`` reads them as container/kserve.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from parity.serving.protocol import RequestConfig

Deployment = Literal["container", "isvc"]
Server = Literal["kserve", "mlserver", "mlserver-mlflow"]
ImageSource = Literal["upstream", "rock", "rock-stable"]
Method = Literal["predict", "proba", "native", "label", "logits"]

DEPLOYMENTS: tuple[Deployment, ...] = ("container", "isvc")
SERVERS: tuple[Server, ...] = ("kserve", "mlserver", "mlserver-mlflow")
IMAGE_SOURCES: tuple[ImageSource, ...] = ("upstream", "rock", "rock-stable")
METHODS: tuple[Method, ...] = ("predict", "proba", "native", "label", "logits")

_TAIL = r"(predict|proba|native|label|logits)\.([\w-]+)\.(null|nan|native)\.b(\d+)(?:\.r(\d+))?"
_ID = re.compile(
    r"(container|isvc)\.(kserve|mlserver-mlflow|mlserver)\.(upstream|rock-stable|rock)\." + _TAIL
)
_LEGACY = re.compile(r"(upstream|rock)\." + _TAIL)


@dataclass(frozen=True)
class ServingPath:
    deployment: Deployment
    server: Server
    source: ImageSource
    method: Method
    request: RequestConfig
    rows: int | None = None  # replayed only the first ``rows`` golden rows

    @property
    def id(self) -> str:
        tail = f".r{self.rows}" if self.rows is not None else ""
        return (
            f"{self.deployment}.{self.server}.{self.source}.{self.method}.{self.request.id}{tail}"
        )

    @classmethod
    def parse(cls, path_id: str) -> ServingPath:
        m = _ID.fullmatch(path_id)
        if m is not None:
            deployment, server, source, method, wire, missing, batch, rows = m.groups()
        else:
            legacy = _LEGACY.fullmatch(path_id)
            if legacy is None:
                raise ValueError(f"not a serving path id: {path_id!r}")
            deployment, server = "container", "kserve"
            source, method, wire, missing, batch, rows = legacy.groups()
        request = RequestConfig.parse(wire, missing, int(batch))
        limit = int(rows) if rows is not None else None
        return cls(deployment, server, source, method, request, limit)  # pyright: ignore[reportArgumentType]
