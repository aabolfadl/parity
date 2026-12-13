"""The KServe model servers parity drives, and the two builds of each.

Each runtime exists in up to three builds:

  upstream     the image KServe publishes for the release (``kserve/<runtime>:v0.17.0``)
  rock         Canonical's rebuild from ``canonical/kserve-rocks`` that the ``kserve-controller``
               charm on ``canonical/kserve-operators`` main deploys by default
               (``charms/kserve-controller/src/default-custom-images.json``, commit 0de5a3c,
               12 November 2026)
  rock-stable  the rebuild the ``0.17/stable`` charm (revision 1366, Charmed Kubeflow 1.11)
               actually deployed on the study's cluster, read from its ClusterServingRuntimes on
               3 December 2026. For sklearnserver and xgbserver it is an older build than main's

Image *digests* are resolved and recorded at run time, so a tag that moves later cannot
silently change a result.

The container settings copy the charm's ``ServingRuntime`` manifests
(``src/templates/serving_runtimes_manifests.yaml.j2``): the same arguments (including
``--nthread=1`` for XGBoost and LightGBM), a limit of 1 CPU and 2 GiB, a non-root user and no
capabilities. None of the three runtimes sets ``PREDICT_PROBA``, so by default sklearnserver
returns ``predict()``: hard labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# What the server is asked to return (paths.Method). sklearnserver can return either predict()
# or predict_proba(), chosen by the PREDICT_PROBA environment variable; xgbserver and lgbserver
# always return the booster's prediction, which for a binary objective is P(positive).
from parity.serving.paths import IMAGE_SOURCES, ImageSource, Method

__all__ = ["IMAGE_SOURCES", "RUNTIMES", "ImageSource", "Method", "Runtime", "runtime"]

KSERVE_VERSION = "0.17.0"
MODEL_DIR = "/mnt/models"
HTTP_PORT = 8080
KSERVE_GRPC_PORT = 8081  # kserve.constants.DEFAULT_GRPC_PORT; gRPC is on by default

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
    grpc_port: int = KSERVE_GRPC_PORT
    # Server flags that select what a method returns (huggingfaceserver's output switches).
    method_args: tuple[tuple[Method, tuple[str, ...]], ...] = ()

    def args(self, model_name: str, method: Method | None = None) -> list[str]:
        return [
            f"--model_name={model_name}",
            f"--model_dir={MODEL_DIR}",
            f"--http_port={HTTP_PORT}",
            *self.extra_args,
            *(flag for m, flags in self.method_args if m == method for flag in flags),
        ]

    def env(self, method: Method) -> dict[str, str]:
        if method == "proba":
            return {"PREDICT_PROBA": "true"}
        return {}

    def output_kind(self, method: Method) -> Literal["label", "proba", "score", "logits"]:
        """label: a class per row; proba: one probability per class; score: P(positive);
        logits: a transformer's raw class scores."""
        if method in ("predict", "label"):
            return "label"
        if method == "proba":
            return "proba"
        if method == "logits":
            return "logits"
        return "score"


RUNTIMES: dict[str, Runtime] = {
    "sklearnserver": Runtime(
        name="sklearnserver",
        model_format="sklearn",
        images={
            "upstream": f"docker.io/kserve/sklearnserver:v{KSERVE_VERSION}",
            "rock": "docker.io/charmedkubeflow/sklearnserver:0.17.0-f21ce1c-20261110140307",
            "rock-stable": "docker.io/charmedkubeflow/sklearnserver:0.17.0-58a95a5",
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
            "rock-stable": "docker.io/charmedkubeflow/xgbserver:0.17.0-dfa4177",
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
            "rock-stable": "docker.io/charmedkubeflow/lgbserver:0.17.0-1ddb2d3",  # same build
        },
        extra_args=("--nthread=1",),
        model_extensions=(".bst",),
        methods=("native",),
    ),
    # The text classifiers. The ClusterServingRuntime passes only --model_name; KServe adds the
    # model directory when storageUri is set. With no output flag the server returns the argmax
    # class; --return_probabilities returns softmax values rounded to four decimals (encoder
    # model, KServe 0.17); --return_raw_logits returns the logits.
    "huggingfaceserver": Runtime(
        name="huggingfaceserver",
        model_format="huggingface",
        images={
            "upstream": f"docker.io/kserve/huggingfaceserver:v{KSERVE_VERSION}",
            "rock": "docker.io/charmedkubeflow/huggingfaceserver-cpu:0.17.0-c88de31",
            "rock-stable": "docker.io/charmedkubeflow/huggingfaceserver-cpu:0.17.0-c88de31",
        },
        extra_args=(),
        model_extensions=(".safetensors",),
        methods=("label", "proba", "logits"),
        method_args=(
            ("proba", ("--return_probabilities",)),
            ("logits", ("--return_raw_logits",)),
        ),
    ),
}


def runtime(name: str) -> Runtime:
    try:
        return RUNTIMES[name]
    except KeyError:
        raise KeyError(f"no runtime named {name!r}; known: {', '.join(RUNTIMES)}") from None
