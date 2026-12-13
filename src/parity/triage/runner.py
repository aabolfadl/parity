# pyright: reportMissingImports=false
"""The code triage runs *inside* an environment: the reference venv, a serving image, a pod.

It is one self-contained file. parity sends its source and a request to ``python -c BOOTSTRAP``
over stdin, so the same code runs wherever a Python interpreter does: in-process on the host, in
``docker run`` against a KServe image or a rock, or in ``kubectl exec`` inside a pod on a
cluster. It imports only the standard library and NumPy at module level, and it must stay valid
Python 3.10 (MLServer 1.5.0's image runs 3.10). Everything else (scikit-learn, XGBoost,
LightGBM, KServe, MLServer, transformers) is imported by the operation that needs it, from
whatever the environment has installed. That is the point: the operation runs on the
environment's own libraries and the server's own code.

Wire format (both directions): one JSON header line, then the blobs it lists, back to back, as
raw bytes. A blob is a model file or a ``.npy`` array (object arrays are pickled, which is how a
decoded V1 batch holding ``None`` survives the trip). Responses start after a marker line,
because libraries print to stdout; the runner also points fd 1 at stderr while it works.

Operations (``op``), run in order; each one's result is stored under its ``id``:

  env      Python, the packages that matter, CPU model and flags, BLAS as threadpoolctl sees it
  files    write blobs into a directory (a model directory the way a server sees /mnt/models)
  load     load a model: a pickle (scikit-learn), an XGBoost or LightGBM booster, or the
           serving runtime's own model class (KServe's SKLearnModel, XGBoostModel,
           LightGBMModel; MLServer's SKLearnModel)
  decode   turn request bodies into the array the server hands to the model, with the server's
           own decoder (KServe: orjson + get_predict_input for V1, FastAPI's json.loads +
           pydantic + InferRequest for V2, InferRequest.from_grpc for gRPC; MLServer: its
           NumpyRequestCodec)
  score    call a loaded model on an array (a sent blob or a decode result), in batches
  serve    call the runtime's model class on request bodies, in process: everything the server
           does except HTTP
"""

from __future__ import annotations

import io
import json
import os
import platform
import sys
import tempfile
import traceback

MARKER = b"@@parity-triage-response@@\n"

# Run with: python -c BOOTSTRAP < (source line, request header line, blobs...)
BOOTSTRAP = (
    "import sys,json;src=json.loads(sys.stdin.buffer.readline());"
    "g={'__name__':'parity_triage_runner'};exec(compile(src,'parity_triage_runner','exec'),g);"
    "g['main']()"
)

PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "pandas",
    "joblib",
    "threadpoolctl",
    "kserve",
    "mlserver",
    "mlserver-sklearn",
    "mlserver-xgboost",
    "mlserver-lightgbm",
    "mlserver-mlflow",
    "mlflow",
    "torch",
    "transformers",
    "tokenizers",
    "huggingfaceserver",
    "orjson",
    "pydantic",
    "fastapi",
)


# ---------------------------------------------------------------------------------------------
# blobs


def _read_exact(stream, n):
    chunks, left = [], n
    while left:
        chunk = stream.read(min(left, 1 << 22))
        if not chunk:
            raise EOFError(f"stdin ended {left} bytes early")
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def _to_npy(array):
    import numpy as np

    buf = io.BytesIO()
    np.save(buf, np.asarray(array), allow_pickle=True)
    return buf.getvalue()


def _from_npy(data):
    import numpy as np

    return np.load(io.BytesIO(data), allow_pickle=True)


# ---------------------------------------------------------------------------------------------
# env


def _cpu():
    out = {"machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        out["affinity"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    try:
        with open("/proc/cpuinfo") as f:
            info = f.read()
        for line in info.splitlines():
            if line.startswith("model name") and "model" not in out:
                out["model"] = line.split(":", 1)[1].strip()
            if line.startswith("flags") and "flags" not in out:
                flags = set(line.split(":", 1)[1].split())
                keep = ("avx", "avx2", "fma", "avx512f", "avx512_vnni", "amx_tile", "f16c")
                out["flags"] = sorted(f for f in keep if f in flags)
    except OSError:
        pass
    try:  # the CPU quota a container runs under
        with open("/sys/fs/cgroup/cpu.max") as f:
            out["cgroup_cpu_max"] = f.read().strip()
    except OSError:
        pass
    return out


PEBBLE_LAYERS = "/var/lib/pebble/default/layers"


def _service_env():
    """The environment a rock's Pebble layers give its services. A rock starts its server through
    Pebble, so variables such as PYTHONPATH (the huggingfaceserver rock needs it to import its
    model class) are not in the image's own environment. The layers are YAML, read here without
    a YAML library: each service's ``environment:`` block of ``KEY: value`` lines."""
    import glob

    env = {}
    for path in sorted(glob.glob(os.path.join(PEBBLE_LAYERS, "*.yaml"))):
        with open(path) as f:
            lines = f.read().splitlines()
        block = None
        for line in lines:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            if block is not None and indent <= block:
                block = None
            if text == "environment:":
                block = indent
            elif block is not None and ":" in text:
                key, value = text.split(":", 1)
                env[key.strip()] = value.strip().strip("'\"")
    return env


def _apply_service_env():
    """Apply the rock's service environment before anything is imported, as Pebble would.
    LD_PRELOAD takes effect only when a process starts, so it is reported, not applied."""
    env = _service_env()
    applied = {}
    for key, value in env.items():
        if key == "LD_PRELOAD":
            continue
        if key == "PYTHONPATH":
            for entry in reversed([e for e in value.split(":") if e]):
                if entry not in sys.path:
                    sys.path.insert(0, entry)
        os.environ[key] = value
        applied[key] = value
    return {"applied": applied, "not_applied": sorted(set(env) - set(applied))}


def op_env(state, op):
    try:
        import importlib.metadata as md

        versions = {}
        for name in PACKAGES:
            try:
                versions[name] = md.version(name)
            except md.PackageNotFoundError:
                pass
    except ImportError:
        versions = {}
    out = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "packages": versions,
        "cpu": _cpu(),
        "threads_env": {
            k: os.environ[k]
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            if k in os.environ
        },
        "service_env": state.get("service_env"),
    }
    try:
        import numpy  # noqa: F401  (load NumPy's BLAS so threadpoolctl sees it)
        from threadpoolctl import threadpool_info

        out["blas"] = [
            {k: p.get(k) for k in ("internal_api", "version", "architecture", "num_threads")}
            for p in threadpool_info()
        ]
    except Exception as e:  # threadpoolctl is absent from some images
        out["blas"] = {"error": repr(e)}
    return out


# ---------------------------------------------------------------------------------------------
# files and models


def op_files(state, op):
    root = os.path.join(state["tmp"], op.get("dir", "model"))
    for name in op["blobs"]:
        rel = op["paths"].get(name, name) if "paths" in op else name
        path = os.path.join(root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(state["blobs"][name])
    state["dirs"][op.get("dir", "model")] = root
    return {"dir": root, "files": sorted(os.listdir(root))}


def _model_dir(state, op):
    return state["dirs"][op.get("dir", "model")]


def op_load(state, op):
    loader = op["loader"]
    directory = _model_dir(state, op)
    path = os.path.join(directory, op["file"]) if op.get("file") else directory
    overrides = op.get("overrides") or {}
    if loader == "pickle":
        import joblib

        model = joblib.load(path)
        if overrides:
            model.set_params(**overrides)
        kind = "sklearn"
    elif loader == "xgb-booster":
        import xgboost as xgb

        model = xgb.Booster(params=overrides or None, model_file=path)
        kind = "xgb"
    elif loader == "lgb-booster":
        import lightgbm as lgb

        model = lgb.Booster(model_file=path, params=overrides or None)
        kind = "lgb"
    elif loader == "mlflow-native":
        import importlib

        model = importlib.import_module(f"mlflow.{op['flavor']}").load_model(directory)
        if overrides:
            model.set_params(**overrides)
        kind = "sklearn"  # the scikit-learn API every native flavor here exposes
    elif loader == "mlflow-pyfunc":
        import mlflow.pyfunc

        model = mlflow.pyfunc.load_model(directory)
        kind = "pyfunc"
    elif loader.startswith("kserve-"):
        model = _load_kserve(loader, op["model_name"], directory, op.get("nthread", 1))
        kind = loader
    elif loader.startswith("mlserver-"):
        model = _load_mlserver(loader, op["model_name"], directory, op["file"])
        kind = loader
    else:
        raise ValueError(f"unknown loader {loader!r}")
    state["models"][op["id"]] = {"model": model, "kind": kind, "positive": op.get("positive", 1)}
    return {"kind": kind, "type": type(model).__module__ + "." + type(model).__name__}


def _load_kserve(loader, name, directory, nthread):
    if loader == "kserve-sklearn":
        from sklearnserver.model import SKLearnModel

        model = SKLearnModel(name, directory)
    elif loader == "kserve-xgb":
        from xgbserver.model import XGBoostModel

        model = XGBoostModel(name, directory, nthread)
    elif loader == "kserve-lgb":
        from lgbserver.model import LightGBMModel

        model = LightGBMModel(name, directory, nthread)
    else:
        raise ValueError(f"unknown KServe runtime {loader!r}")
    model.load()
    return model


def _load_mlserver(loader, name, directory, file):
    import asyncio

    from mlserver.settings import ModelParameters, ModelSettings

    if loader == "mlserver-sklearn":
        from mlserver_sklearn import SKLearnModel as cls
    elif loader == "mlserver-xgboost":
        from mlserver_xgboost import XGBoostModel as cls
    elif loader == "mlserver-lightgbm":
        from mlserver_lightgbm import LightGBMModel as cls
    elif loader == "mlserver-mlflow":
        from mlserver_mlflow import MLflowRuntime as cls
    else:
        raise ValueError(f"unknown MLServer runtime {loader!r}")
    uri = os.path.join(directory, file) if file else directory
    settings = ModelSettings(name=name, implementation=cls, parameters=ModelParameters(uri=uri))
    model = cls(settings)
    asyncio.run(model.load())
    return model


# ---------------------------------------------------------------------------------------------
# decoding: the array the server hands to the model


def _kserve_dataplane():
    from kserve.model_repository import ModelRepository
    from kserve.protocol.dataplane import DataPlane

    return DataPlane(model_registry=ModelRepository())


def _kserve_payload(protocol, body, model_name):
    """The object KServe's REST or gRPC handler passes to the model's ``predict``."""
    if protocol == "v1":
        # V1Endpoints.predict: the raw body goes to DataPlane.decode, which parses it with orjson.
        payload, _ = _kserve_dataplane().decode(
            body=body, headers={"content-type": "application/json"}
        )
        return payload
    if protocol == "v2":
        # V2Endpoints.infer: FastAPI parses the JSON body (Starlette's json.loads) into the
        # InferenceRequest pydantic model, then DataPlane.decode builds an InferRequest.
        from kserve.protocol.rest.v2_datamodels import InferenceRequest

        request = InferenceRequest.model_validate(json.loads(body))
        payload, _ = _kserve_dataplane().decode(
            body=request, headers={}, protocol_version="v2", model_name=model_name
        )
        return payload
    if protocol == "grpc":
        from kserve.protocol.grpc import grpc_predict_v2_pb2 as pb
        from kserve.protocol.infer_type import InferRequest

        message = pb.ModelInferRequest()
        message.ParseFromString(body)
        return InferRequest.from_grpc(message)
    raise ValueError(f"unknown protocol {protocol!r}")


def _mlserver_request(protocol, body, model_name):
    if protocol != "v2":
        raise ValueError("MLServer is driven over V2 REST here")
    from mlserver.types import InferenceRequest

    # FastAPI validates the parsed JSON into the request model: pydantic v2's model_validate,
    # or v1's parse_obj (MLServer 1.5 is on pydantic v1).
    validate = getattr(InferenceRequest, "model_validate", None) or InferenceRequest.parse_obj
    return validate(json.loads(body))


def _decode_one(server, protocol, body, model_name, columns):
    if server == "kserve":
        from kserve.utils.utils import get_predict_input

        payload = _kserve_payload(protocol, body, model_name)
        return get_predict_input(payload, columns=columns)
    if server == "mlserver":
        from mlserver.codecs import NumpyRequestCodec

        return NumpyRequestCodec.decode_request(_mlserver_request(protocol, body, model_name))
    raise ValueError(f"unknown server {server!r}")


def op_decode(state, op):
    """One array per request body, as the server sees them: a batch holding None decodes to an
    object array while its neighbours stay float64, and joining them would hide that. A body
    the server refuses becomes that many failed rows (``op["rows"]``), as it does when served:
    only when every body is refused does the op fail."""
    import numpy as np

    names, parts, failed, errors = [], [], [], []
    rows = op.get("rows") or [None] * len(op["bodies"])
    for i, body in enumerate(op["bodies"]):
        name = f"{op['id']}/{i}"
        names.append(name)
        try:
            part = _decode_one(
                op["server"],
                op["protocol"],
                state["blobs"][body],
                op.get("model_name", "m"),
                op.get("columns"),
            )
        except Exception as e:
            if rows[i] is None:
                raise
            failed.append(i)
            errors.append(e)
            state["failed_rows"][name] = rows[i]
            continue
        part = part.to_numpy() if hasattr(part, "iloc") else np.asarray(part)
        state["arrays"][name] = part
        parts.append(part)
        if op.get("return_parts"):
            state["outputs"].append(name)
    if not parts and errors:
        raise errors[0]
    state["parts"][op["id"]] = names
    dtypes = sorted({str(p.dtype) for p in parts})
    kinds = sorted({type(v).__name__ for p in parts if p.dtype == object for v in p.ravel()})
    out = {
        "dtypes": dtypes,
        "rows": int(sum(len(p) for p in parts)),
        "object_kinds": kinds,
        "parts": len(names),
        "failed": failed,
        "rows_failed": int(sum(rows[i] for i in failed)),
    }
    if errors:
        out["error"] = _clip(f"{type(errors[0]).__name__}: {errors[0]}")
    return out


# ---------------------------------------------------------------------------------------------
# scoring


def _array(state, name):
    if name in state["arrays"]:
        return state["arrays"][name]
    array = _from_npy(state["blobs"][name])
    state["arrays"][name] = array
    return array


def _model(state, name):
    """A loaded model. One that failed to load raises its own error again, so an operation
    that needed it fails with the reason (a pickle the image can't read), not a KeyError."""
    if name not in state["models"] and name in state["failures"]:
        raise state["failures"][name]
    return state["models"][name]


def _call(entry, X, method):
    import numpy as np

    model, kind = entry["model"], entry["kind"]
    if kind == "sklearn":
        if method == "proba":
            return np.asarray(model.predict_proba(X))[:, entry["positive"]]
        if method == "predict":
            return np.asarray(model.predict(X))
        if method == "decision":
            return np.asarray(model.decision_function(X))
        raise ValueError(f"unknown method {method!r} for scikit-learn")
    if kind in ("xgb", "lgb"):
        if kind == "xgb":
            import xgboost as xgb

            score = np.asarray(model.predict(xgb.DMatrix(X, nthread=1)))
        else:
            score = np.asarray(model.predict(X))
        if method == "predict":
            # XGBClassifier.predict and LGBMClassifier.predict on a binary model: P(positive) > 0.5
            return (score > 0.5).astype(np.float64)
        return score
    if kind == "pyfunc":
        if method != "predict":
            raise ValueError("an MLflow pyfunc model only predicts")
        return np.asarray(model.predict(X)).reshape(len(X), -1)[:, 0]
    raise ValueError(f"score needs a plain model, not {kind}")


def _inputs(state, op):
    """The arrays a score reads: one array, a list of them, or the parts of a decode. A part
    the server refused is an int: its row count."""
    spec = op["input"]
    if isinstance(spec, str) and spec in state["parts"]:
        spec = state["parts"][spec]
    names = [spec] if isinstance(spec, str) else list(spec)
    failed = {**state["failed_rows"], **op.get("failed_rows", {})}
    return [failed[name] if name in failed else _array(state, name) for name in names]


def _join(parts):
    """Concatenate per-body results, with NaN rows for the bodies that failed (ints)."""
    import numpy as np

    done = [np.asarray(p) for p in parts if not isinstance(p, int)]
    if not done:
        return np.empty(0)
    tail = done[0].shape[1:]
    out = []
    for p in parts:
        out.append(np.full((p, *tail), np.nan) if isinstance(p, int) else np.asarray(p))
    return np.concatenate(out, axis=0)


def op_score(state, op):
    entry = _model(state, op["model"])
    parts = []
    for X in _inputs(state, op):
        if isinstance(X, int):
            parts.append(X)
            continue
        batch = op.get("batch") or len(X)
        parts.extend(_call(entry, X[i : i + batch], op["method"]) for i in range(0, len(X), batch))
    out = _join(parts)
    state["arrays"][op["id"]] = out
    state["outputs"].append(op["id"])
    return {"dtype": str(out.dtype), "shape": list(out.shape)}


# ---------------------------------------------------------------------------------------------
# serving in process


def _kserve_result(response):
    import numpy as np

    if isinstance(response, dict):
        return np.asarray(response["predictions"])
    return np.asarray(response.outputs[0].as_numpy())


def _mlserver_result(response, output):
    import numpy as np
    from mlserver.codecs import NumpyCodec

    outputs = {o.name: o for o in response.outputs}
    chosen = outputs.get(output) if output else response.outputs[0]
    return np.asarray(NumpyCodec.decode_output(chosen))


def op_serve(state, op):
    import asyncio

    entry = _model(state, op["model"])
    model, kind = entry["model"], entry["kind"]
    if op.get("env"):
        os.environ.update(op["env"])
    if not kind.startswith(("kserve-", "mlserver-")):
        raise ValueError(f"serve needs a runtime model class, not {kind}")
    parts, errors = [], []
    rows = op.get("rows") or [None] * len(op["bodies"])
    for i, name in enumerate(op["bodies"]):
        body = state["blobs"][name]
        try:
            if kind.startswith("kserve-"):
                payload = _kserve_payload(op["protocol"], body, op.get("model_name", "m"))
                parts.append(_kserve_result(model.predict(payload)))
            else:
                request = _mlserver_request(op["protocol"], body, op.get("model_name", "m"))
                response = asyncio.run(model.predict(request))
                parts.append(_mlserver_result(response, op.get("output")))
        except Exception as e:
            if rows[i] is None:
                raise
            errors.append(e)
            parts.append(rows[i])  # the body's rows fail, as they did when served
    if errors and all(isinstance(p, int) for p in parts):
        raise errors[0]
    out = _join(parts)
    state["arrays"][op["id"]] = out
    state["outputs"].append(op["id"])
    result = {"dtype": str(out.dtype), "shape": list(out.shape)}
    if errors:
        failed = [i for i, p in enumerate(parts) if isinstance(p, int)]
        result.update(
            failed=failed,
            rows_failed=int(sum(parts[i] for i in failed)),
            error=_clip(f"{type(errors[0]).__name__}: {errors[0]}"),
        )
    return result


# ---------------------------------------------------------------------------------------------
# text classifiers (transformers, and huggingfaceserver's own model class)


def op_hf_load(state, op):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = _model_dir(state, op)
    if op.get("threads"):
        torch.set_num_threads(int(op["threads"]))
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = AutoModelForSequenceClassification.from_pretrained(directory, dtype=torch.float32)
    model.eval()
    state["models"][op["id"]] = {"model": model, "tokenizer": tokenizer, "kind": "hf"}
    return {
        "torch_threads": torch.get_num_threads(),
        "labels": model.config.num_labels,
        "max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
    }


def op_hf_logits(state, op):
    """Logits for rows of text. ``pair`` tokenizes each row's sentences as a pair, one row per
    forward pass (the reference). ``joined`` sends each row as one string (a pair joined by the
    separator, as huggingfaceserver must receive it) in padded batches, as the server does."""
    import numpy as np
    import torch

    entry = _model(state, op["model"])
    model, tokenizer = entry["model"], entry["tokenizer"]
    rows = json.loads(state["blobs"][op["texts"]])
    batch = op.get("batch") or 1
    out = []
    with torch.inference_mode():
        if op["mode"] == "pair":
            for row in rows:
                enc = tokenizer(*row, return_tensors="pt", truncation=True)
                out.append(model(**enc).logits.numpy())
        else:
            sep = op.get("separator", " [SEP] ")
            texts = [sep.join(r) for r in rows]
            for i in range(0, len(texts), batch):
                enc = tokenizer(
                    texts[i : i + batch],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=op.get("max_length"),
                )
                out.append(model(**enc).logits.numpy())
    logits = np.concatenate(out, axis=0).astype(np.float32)
    state["arrays"][op["id"]] = logits
    state["outputs"].append(op["id"])
    return {"shape": list(logits.shape), "torch_threads": torch.get_num_threads()}


def op_hf_serve(state, op):
    """huggingfaceserver's model, built by the server's own ``load_model()`` from the arguments
    the pod got (``__main__`` parses ``sys.argv`` when it is imported), then called in process
    on V1 bodies. Building the model class by hand would miss what ``__main__`` sets, such as
    ``do_lower_case=True``, which also strips accents in an uncased tokenizer."""
    import asyncio
    import importlib

    import numpy as np
    import torch

    directory = _model_dir(state, op)
    argv = [
        "huggingfaceserver",
        f"--model_name={op.get('model_name', 'm')}",
        f"--model_dir={directory}",
        *op.get("args", ["--return_raw_logits"]),
    ]
    saved = sys.argv
    sys.argv = argv
    try:
        main = importlib.import_module("huggingfaceserver.__main__")
        model = main.load_model()
    finally:
        sys.argv = saved
    rows = []
    for name in op["bodies"]:
        payload = json.loads(state["blobs"][name])
        response = asyncio.run(model(payload, headers={}))
        if isinstance(response, tuple):
            response = response[0]
        for p in response["predictions"]:
            rows.append([float(p[k]) for k in sorted(p, key=lambda k: int(k))])
    logits = np.asarray(rows, dtype=np.float64)
    state["arrays"][op["id"]] = logits
    state["outputs"].append(op["id"])
    return {
        "shape": list(logits.shape),
        "torch_threads": torch.get_num_threads(),
        "argv": argv[1:],
        "model_class": type(model).__name__,
    }


OPS = {
    "hf_load": op_hf_load,
    "hf_logits": op_hf_logits,
    "hf_serve": op_hf_serve,
    "env": op_env,
    "files": op_files,
    "load": op_load,
    "decode": op_decode,
    "score": op_score,
    "serve": op_serve,
}


# ---------------------------------------------------------------------------------------------
# entry point


def _clip(text, head=600, tail=1200):
    """A long message's start and end: MLflow puts the reason after a dump of the input."""
    if len(text) <= head + tail:
        return text
    return f"{text[:head]} [...] {text[-tail:]}"


def run(header, blobs):
    """Run every operation; one that fails records its error and the rest still run."""
    state = {
        "blobs": blobs,
        "arrays": {},
        "parts": {},
        "models": {},
        "dirs": {},
        "outputs": [],
        "failed_rows": {},
        "tmp": tempfile.mkdtemp(prefix="parity-triage-"),
        "service_env": _apply_service_env(),
        "failures": {},
    }
    results = {}
    for op in header["ops"]:
        key = op.get("id", op["op"])
        try:
            results[key] = {"ok": True, **OPS[op["op"]](state, op)}
        except BaseException as e:  # a crash is a finding (a model that can't load)
            if isinstance(e, KeyboardInterrupt):
                raise
            state["failures"][key] = e
            results[key] = {
                "ok": False,
                "error": _clip(f"{type(e).__name__}: {e}"),
                "traceback": traceback.format_exc()[-4000:],
            }
    send = [k for k in header.get("return", state["outputs"]) if k in state["arrays"]]
    out_blobs = [(k, _to_npy(state["arrays"][k])) for k in send]
    return results, out_blobs


def main():
    stdin = sys.stdin.buffer
    header = json.loads(stdin.readline())
    blobs = {b["name"]: _read_exact(stdin, b["size"]) for b in header.get("blobs", [])}
    out_fd = os.dup(1)  # keep the real stdout for the response
    os.dup2(2, 1)  # anything a library prints goes to stderr
    sys.stdout = sys.stderr
    results, out_blobs = run(header, blobs)
    response = {"results": results, "blobs": [{"name": k, "size": len(v)} for k, v in out_blobs]}
    with os.fdopen(out_fd, "wb") as out:
        out.write(MARKER)
        out.write(json.dumps(response).encode() + b"\n")
        for _, data in out_blobs:
            out.write(data)
        out.flush()


if __name__ == "__main__":
    main()
