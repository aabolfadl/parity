"""Path ids name where every served record lives; old and new forms must both parse."""

import pytest

from parity.serving.paths import ServingPath
from parity.serving.protocol import RequestConfig


@pytest.mark.parametrize(
    "path_id",
    [
        "container.kserve.upstream.proba.v1.null.b32",
        "container.kserve.rock-stable.native.grpc-fp64.native.b1",
        "isvc.mlserver.upstream.proba.v2-fp64.null.b32",
        "isvc.mlserver-mlflow.upstream.predict.v2-fp32.nan.b256",
        "container.kserve.rock.logits.v1.null.b8",
        "container.kserve.upstream.proba.v1.null.b1.r1000",
    ],
)
def test_ids_round_trip(path_id: str) -> None:
    assert ServingPath.parse(path_id).id == path_id


def test_parts_are_named() -> None:
    p = ServingPath.parse("isvc.mlserver-mlflow.upstream.predict.grpc-fp32.native.b1")
    assert (p.deployment, p.server, p.source, p.method) == (
        "isvc",
        "mlserver-mlflow",
        "upstream",
        "predict",
    )
    assert p.request == RequestConfig("grpc", "FP32", "native", 1)


def test_week_two_ids_read_as_container_kserve() -> None:
    p = ServingPath.parse("rock.proba.v2-fp32.null.b32")
    assert (p.deployment, p.server, p.source) == ("container", "kserve", "rock")
    assert p.id == "container.kserve.rock.proba.v2-fp32.null.b32"


@pytest.mark.parametrize(
    "bad",
    ["", "container.kserve.upstream.proba.v3.null.b32", "isvc.triton.upstream.proba.v1.null.b1"],
)
def test_rejects_unknown_ids(bad: str) -> None:
    with pytest.raises(ValueError):
        ServingPath.parse(bad)


def test_a_row_limit_gets_its_own_id() -> None:
    full = ServingPath.parse("container.kserve.upstream.proba.v1.null.b1")
    part = ServingPath.parse("container.kserve.upstream.proba.v1.null.b1.r1000")
    assert (full.rows, part.rows) == (None, 1000)
    assert full.id != part.id
