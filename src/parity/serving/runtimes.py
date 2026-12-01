"""The KServe model servers parity drives, and the two builds of each.

Each runtime exists twice:

  upstream  the image KServe publishes for the release (``kserve/<runtime>:v0.17.0``)
  rock      Canonical's rebuild from ``canonical/kserve-rocks``, the image Charmed Kubeflow
            actually deploys

The rock references are the defaults of the ``kserve-controller`` charm
(``charms/kserve-controller/src/default-custom-images.json`` on ``canonical/kserve-operators``
main, commit 0de5a3c, 12 November 2026). Image *digests* are resolved and recorded at run time,
so a tag that moves later cannot silently change a result.

The container settings copy the charm's ``ServingRuntime`` manifests
(``src/templates/serving_runtimes_manifests.yaml.j2``): the same arguments (including
``--nthread=1`` for XGBoost and LightGBM), a limit of 1 CPU and 2 GiB, a non-root user and no
capabilities. None of the three runtimes sets ``PREDICT_PROBA``, so by default sklearnserver
returns ``predict()``: hard labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ImageSource = Literal["upstream", "rock"]
IMAGE_SOURCES: tuple[ImageSource, ...] = ("upstream", "rock")

# What the server is asked to return. sklearnserver can return either, chosen by the
# PREDICT_PROBA environment variable; xgbserver and lgbserver always return the booster's
# prediction, which for a binary:logistic / binary objective is P(positive).
Method = Literal["predict", "proba", "native"]

KSERVE_VERSION = "0.17.0"
MODEL_DIR = "/mnt/models"
HTTP_PORT = 8080

# The ServingRuntime resources and security context Charmed Kubeflow ships.
CPU_LIMIT = "1"
MEMORY_LIMIT = "2g"


@dataclass(frozen=True)
class Runtime:
    name: str
    model_format: str  # supportedModelFormats[].name in the ServingRuntime
    images: dict[ImageSource, str]
    extra_args: tuple[str, ...]
    model_extensions: tuple[str, ...]  # files the server's load() accepts in model_dir
    methods: tuple[Method, ...]

    def args(self, model_name: str) -> list[str]:
        return [
            f"--model_name={model_name}",
            f"--model_dir={MODEL_DIR}",
            f"--http_port={HTTP_PORT}",
            *self.extra_args,
        ]

    def env(self, method: Method) -> dict[str, str]:
        if method == "proba":
            return {"PREDICT_PROBA": "true"}
        return {}

    def output_kind(self, method: Method) -> Literal["label", "proba", "score"]:
        """label: a class per row; proba: one probability per class; score: P(positive)."""
        if method == "predict":
            return "label"
        if method == "proba":
            return "proba"
        return "score"


RUNTIMES: dict[str, Runtime] = {
    "sklearnserver": Runtime(
        name="sklearnserver",
        model_format="sklearn",
        images={
            "upstream": f"docker.io/kserve/sklearnserver:v{KSERVE_VERSION}",
            "rock": "docker.io/charmedkubeflow/sklearnserver:0.17.0-f21ce1c-20261110140307",
        },
        extra_args=(),
        model_extensions=(".joblib", ".pkl", ".pickle"),
        methods=("predict", "proba"),
    ),
    "xgbserver": Runtime(
        name="xgbserver",
        model_format="xgboost",
        images={
            "upstream": f"docker.io/kserve/xgbserver:v{KSERVE_VERSION}",
            "rock": "docker.io/charmedkubeflow/xgbserver:0.17.0-5f4a278-20260825092923",
        },
        extra_args=("--nthread=1",),
        model_extensions=(".bst", ".json", ".ubj"),
        methods=("native",),
    ),
    "lgbserver": Runtime(
        name="lgbserver",
        model_format="lightgbm",
        images={
            "upstream": f"docker.io/kserve/lgbserver:v{KSERVE_VERSION}",
            "rock": "docker.io/charmedkubeflow/lgbserver:0.17.0-1ddb2d3",
        },
        extra_args=("--nthread=1",),
        model_extensions=(".bst",),
        methods=("native",),
    ),
}


def runtime(name: str) -> Runtime:
    try:
        return RUNTIMES[name]
    except KeyError:
        raise KeyError(f"no runtime named {name!r}; known: {', '.join(RUNTIMES)}") from None
