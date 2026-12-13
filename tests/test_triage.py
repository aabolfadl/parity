"""Triage: the runner's wire format, the walk's attribution rules, and the rebuilt requests."""

import io
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from parity.serving import protocol
from parity.serving.proto import grpc_predict_v2_pb2 as pb
from parity.serving.runtimes import RUNTIMES
from parity.triage import executors, runner
from parity.triage.walk import STEPS, Step, _attribute, request_bodies

THRESHOLDS = {"fixed": 0.5, "cost": 0.3, "budget": 0.7}


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(size=200) > 0).astype(int)
    pipe = make_pipeline(SimpleImputer(), LogisticRegression()).fit(X, y)
    joblib.dump(pipe, tmp_path / "model.pkl")
    return tmp_path


def test_the_runner_scores_in_batches_and_reports_failures(model_dir: Path) -> None:
    X = np.random.default_rng(1).normal(size=(10, 3))
    req = executors.Request()
    req.add_model_dir(model_dir, ["model.pkl"])
    req.add_array("X", X)
    req.op("env", id="env")
    req.op("load", id="m", loader="pickle", file="model.pkl")
    req.op("score", id="one", model="m", input="X", method="proba")
    req.op("score", id="threes", model="m", input="X", method="proba", batch=3)
    req.op("score", id="parts", model="m", input=["X", "X"], method="predict")
    req.op("load", id="bad", loader="no-such-loader")
    res = executors.HostExecutor().run(req)

    expected = joblib.load(model_dir / "model.pkl").predict_proba(X)[:, 1]
    assert np.array_equal(res.arrays["one"], expected)
    assert res.arrays["threes"].shape == (10,)
    assert res.arrays["parts"].shape == (20,)
    assert res.results["env"]["python"]
    assert not res.ok("bad") and "unknown loader" in (res.error("bad") or "")


def test_a_response_is_found_after_whatever_libraries_printed() -> None:
    header = {"results": {"x": {"ok": True}}, "blobs": [{"name": "a", "size": 0}]}
    buf = io.BytesIO()
    np.save(buf, np.arange(3.0))
    header["blobs"][0]["size"] = len(buf.getvalue())
    stdout = b"noise from a library\n" + runner.MARKER + json.dumps(header).encode() + b"\n"
    res = executors._parse(stdout + buf.getvalue(), "", 0.0)
    assert np.array_equal(res.arrays["a"], np.arange(3.0))


def test_request_bodies_match_what_the_harness_encodes() -> None:
    X = np.arange(10.0, dtype=np.float64).reshape(5, 2).astype(np.float64)
    X[1, 0] = np.nan
    v1 = protocol.RequestConfig.parse("v1", batch_size=2)
    bodies = request_bodies(X, v1, "m", ())
    assert len(bodies) == 3
    assert bodies[0] == protocol.encode(X[:2], v1)
    assert b"null" in bodies[0]
    grpc = protocol.RequestConfig.parse("grpc-fp64", batch_size=5)
    (body,) = request_bodies(X, grpc, "m", ())
    message = pb.ModelInferRequest()
    message.ParseFromString(body)
    assert np.isnan(message.inputs[0].contents.fp64_contents[2])


def _steps(values: Mapping[str, np.ndarray]) -> list[Step]:
    return [Step(name, values.get(name)) for name in STEPS]


def test_the_cause_is_the_step_that_flips_decisions() -> None:
    ref = np.array([0.1, 0.45, 0.55, 0.9])
    moved = np.array([0.1, 0.45, 0.25, 0.9])  # row 2 crosses 0.5 and 0.3
    values = dict.fromkeys(STEPS[:4], ref) | dict.fromkeys(STEPS[4:], moved)
    out = _attribute(_steps(values), [], ref, THRESHOLDS, False, "float64", 0, {})
    assert out["cause"] == "transport"
    assert out["contributors"] == ["transport"]
    assert out["explained_in_process"]
    assert out["steps"]["transport"]["flips"] == {"fixed": 1, "cost": 1, "budget": 0}


def test_a_forest_jitter_within_its_floor_is_noise() -> None:
    ref = np.array([0.1, 0.45, 0.55, 0.9])
    one_ulp = np.nextafter(ref, 1.0)
    other = np.nextafter(ref, 0.0)  # two jittered draws, 2 ULP apart
    values = dict.fromkeys(("machine", "format", "batch"), ref)
    values |= {"threads": one_ulp, "transport": other, "environment": one_ulp}
    values |= {"server": other, "deployment": other}
    out = _attribute(_steps(values), [], ref, THRESHOLDS, False, "float64", 1, {})
    assert out["cause"] is None
    assert out["contributors"] == []
    assert all(out["steps"][n]["noise"] for n in ("threads", "transport", "server"))


def test_a_step_that_fails_is_the_cause() -> None:
    ref = np.array([0.2, 0.8])
    steps = _steps(dict.fromkeys(STEPS[:5], ref))
    steps[5] = Step("environment", None, "AttributeError: Can't get attribute '_RemainderColsList'")
    out = _attribute(steps, [], ref, THRESHOLDS, False, "float64", 0, {})
    assert out["cause"] == "environment"
    assert "_RemainderColsList" in out["steps"]["environment"]["error"]
    assert out["explained_in_process"]  # the served run failed too: the walk reproduces it

    steps[-1] = Step("deployment", ref)  # but if the server had answered, it isn't explained
    assert not _attribute(steps, [], ref, THRESHOLDS, False, "float64", 0, {})[
        "explained_in_process"
    ]


def test_a_step_on_a_model_that_did_not_load_fails_with_the_load_error(tmp_path: Path) -> None:
    (tmp_path / "model.pkl").write_bytes(b"")  # unpickling raises EOFError
    req = executors.Request()
    req.add_model_dir(tmp_path, ["model.pkl"])
    req.add_array("X", np.zeros((2, 3)))
    req.op("load", id="m", loader="pickle", file="model.pkl")
    req.op("score", id="s", model="m", input="X", method="proba")
    res = executors.HostExecutor().run(req)
    assert res.error("m") == res.error("s")
    assert (res.error("s") or "").startswith("EOFError")


def test_booster_labels_follow_the_classifiers_rule() -> None:
    class Booster:
        def predict(self, X: np.ndarray) -> np.ndarray:
            return np.array([0.2, 0.5, 0.5000001, 0.9])

    labels = runner._call({"model": Booster(), "kind": "lgb"}, np.zeros((4, 1)), "predict")
    assert labels.tolist() == [0.0, 0.0, 1.0, 1.0]  # a tie at 0.5 is the negative class


def test_a_refused_body_scores_as_failed_rows(model_dir: Path) -> None:
    X = np.random.default_rng(2).normal(size=(5, 3))
    req = executors.Request()
    req.add_model_dir(model_dir, ["model.pkl"])
    req.add_array("p/0", X[:2])
    req.add_array("p/2", X[4:])
    req.op("load", id="m", loader="pickle", file="model.pkl")
    names = ["p/0", "p/1", "p/2"]  # p/1, two rows, was refused
    req.op("score", id="s", model="m", input=names, failed_rows={"p/1": 2}, method="proba")
    res = executors.HostExecutor().run(req)
    expected = joblib.load(model_dir / "model.pkl").predict_proba(X)[:, 1]
    got = res.arrays["s"]
    assert np.isnan(got[2:4]).all()
    assert np.array_equal(got[[0, 1, 4]], expected[[0, 1, 4]])


def test_a_partly_refused_run_is_explained_when_the_same_rows_failed() -> None:
    ref = np.array([0.2, 0.8, 0.4, 0.6])
    refused = np.array([0.2, 0.8, np.nan, np.nan])  # the second body held a NaN token
    values = dict.fromkeys(STEPS[:4], ref) | dict.fromkeys(STEPS[4:], refused)
    out = _attribute(_steps(values), [], ref, THRESHOLDS, False, "float64", 0, {})
    assert out["cause"] == "transport"
    assert out["contributors"] == ["transport"]
    assert out["steps"]["transport"]["rows_failed_changed"] == 2
    assert out["explained_in_process"]

    values["deployment"] = np.array([0.2, np.nan, 0.4, np.nan])  # served failed other rows
    out = _attribute(_steps(values), [], ref, THRESHOLDS, False, "float64", 0, {})
    assert not out["explained_in_process"]


def test_label_paths_compare_labels() -> None:
    ref = np.array([0.0, 1.0, 1.0])
    values = dict.fromkeys(STEPS[:-1], ref) | {"deployment": np.array([0.0, 0.0, 1.0])}
    out = _attribute(_steps(values), [], ref, THRESHOLDS, True, "float64", 0, {})
    assert out["cause"] == "deployment"
    assert out["steps"]["deployment"]["flips"] == {"labels": 1}


IMAGE = RUNTIMES["sklearnserver"].images["upstream"]


def _image_present() -> bool:
    proc = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return proc.returncode == 0


@pytest.mark.docker
@pytest.mark.skipif(not _image_present(), reason=f"needs docker and {IMAGE} pulled")
def test_kserve_decodes_a_v1_null_into_an_object_array(model_dir: Path) -> None:
    X = np.array([[0.5, np.nan, 1.0], [0.1, 0.2, 0.3]])
    body = protocol.encode(X, protocol.RequestConfig.parse("v1"))
    req = executors.Request()
    req.add_model_dir(model_dir, ["model.pkl"])
    name = req.add_bytes("body/0", body)
    req.op("decode", id="decoded", server="kserve", protocol="v1", bodies=[name])
    req.op("load", id="srv", loader="kserve-sklearn", model_name="m")
    req.op("serve", id="served", model="srv", protocol="v1", bodies=[name],
           env={"PREDICT_PROBA": "true"})  # fmt: skip
    res = executors.DockerExecutor(IMAGE).run(req)
    assert res.results["decoded"]["dtypes"] == ["object"]
    assert res.results["decoded"]["object_kinds"] == ["NoneType", "float"]
    assert res.arrays["served"].shape == (2, 2)


@pytest.mark.docker
@pytest.mark.skipif(not _image_present(), reason=f"needs docker and {IMAGE} pulled")
def test_kserve_refuses_only_the_v1_body_holding_a_nan_token(model_dir: Path) -> None:
    X = np.array([[0.5, 0.1, 1.0], [0.1, np.nan, 0.3], [0.2, 0.2, 0.2]])
    nan = protocol.RequestConfig.parse("v1", missing="nan", batch_size=1)
    req = executors.Request()
    req.add_model_dir(model_dir, ["model.pkl"])
    names = [req.add_bytes(f"body/{i}", b) for i, b in enumerate(request_bodies(X, nan, "m", ()))]
    req.op("decode", id="decoded", server="kserve", protocol="v1", bodies=names, rows=[1, 1, 1])
    req.op("load", id="plain", loader="pickle", file="model.pkl")
    req.op("score", id="env", model="plain", input="decoded", method="proba")
    req.op("load", id="srv", loader="kserve-sklearn", model_name="m")
    req.op("serve", id="served", model="srv", protocol="v1", bodies=names, rows=[1, 1, 1],
           env={"PREDICT_PROBA": "true"})  # fmt: skip
    res = executors.DockerExecutor(IMAGE).run(req)
    assert res.results["decoded"]["failed"] == [1]
    assert "Unrecognized request format" in res.results["decoded"]["error"]
    assert np.isnan(res.arrays["env"]).tolist() == [False, True, False]
    assert res.results["served"]["failed"] == [1]
    assert res.arrays["served"].shape == (3, 2)


ROCK = RUNTIMES["sklearnserver"].images["rock"]


@pytest.mark.docker
@pytest.mark.skipif(
    subprocess.run(["docker", "image", "inspect", ROCK], capture_output=True).returncode != 0,
    reason=f"needs docker and {ROCK} pulled",
)
def test_the_runner_takes_a_rocks_service_environment(model_dir: Path) -> None:
    req = executors.Request()
    req.add_model_dir(model_dir, ["model.pkl"])
    req.op("env", id="env")
    req.op("load", id="srv", loader="kserve-sklearn", model_name="m")
    res = executors.DockerExecutor(ROCK).run(req)
    assert res.results["env"]["service_env"]["applied"]["PYTHONPATH"] == "/sklearnserver"
    assert res.ok("srv")
