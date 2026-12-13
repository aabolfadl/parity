"""RQ2 for the text classifiers: the same walk, with the stages a transformer has.

  reference    the recorded reference: one example per forward pass, a pair tokenized as a
               pair, on the machine that built the corpus
  machine      the same procedure on the machine triage runs on (a cluster node's CPU picks
               different kernels than a laptop's)
  encoding     each row as the one string huggingfaceserver must receive (a pair joined by
               `` [SEP] ``), still one per pass
  batch        the served batch size, padded the way the server pads (``padding=True``)
  environment  the same, inside the serving image (its torch and transformers)
  server       huggingfaceserver's own model class in process on the V1 bodies
  deployment   what the InferenceService returned

Logits are compared in float32 ULP, row by row; a label flip is a change of argmax. The
probability output (``--return_probabilities``) is the softmax rounded to four decimals, so a
logit change matters there only if it crosses a rounding boundary; that is counted too.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from parity import numerics
from parity.serving import protocol
from parity.serving.paths import ServingPath
from parity.serving.staging import load_staged
from parity.triage.executors import Executor, HostExecutor, Request, RunnerResult
from parity.triage.walk import Walk
from parity.workspace import Workspace

TEXT_STEPS = ("machine", "encoding", "batch", "environment", "server", "deployment")
TEXT_CAUSES = {
    "machine": "the CPU (kernels chosen for the instruction set)",
    "encoding": "the request encoding (a pair sent as one joined string)",
    "batch": "batch size and padding",
    "environment": "library versions in the serving image",
    "server": "the runtime's model code",
    "deployment": "deployment (HTTP, pod, node)",
}


def _softmax4(logits: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    z = logits.astype(np.float32)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    p = e / e.sum(axis=1, keepdims=True)
    return np.round(p.astype(np.float64), 4)


def _cmp(a: NDArray[np.float64], b: NDArray[np.float64]) -> dict[str, Any]:
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    differs = (a32.view(np.uint32) != b32.view(np.uint32)).any(axis=1)
    out: dict[str, Any] = {"rows_changed": int(differs.sum())}
    out["max_ulp"] = int(numerics.ulp_distance(a32, b32).max()) if differs.any() else 0
    out["max_abs"] = float(np.abs(a32.astype(np.float64) - b32.astype(np.float64)).max())
    return out


def run_text_walk(
    sidecar: dict[str, Any],
    frame: pd.DataFrame,
    ws: Workspace,
    image: Executor,
    host: Executor | None = None,
) -> Walk:
    host = host or HostExecutor()
    path = ServingPath.parse(sidecar["path"])
    rec = sidecar["record"]
    record = ws.read_index()[f"{rec['dataset']}/{rec['model']}"]
    staged = load_staged(record, ws)
    from pathlib import Path

    model_dir = Path(staged.path)
    files = sorted(str(p.relative_to(model_dir)) for p in model_dir.rglob("*") if p.is_file())

    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    golden = pd.read_parquet(record.golden_path).set_index("row_id").loc[frame["row_id"]]
    rows = [[str(v) for v in r] for r in golden[schema["text_fields"]].itertuples(index=False)]
    ref = pd.read_parquet(ws.reference_dir(record.dataset) / f"{record.model}.parquet")
    ref = ref.set_index("row_id").loc[frame["row_id"]]
    classes = [c.removeprefix("logit_") for c in ref.columns if c.startswith("logit_")]
    reference = ref[[f"logit_{c}" for c in classes]].to_numpy(dtype=np.float64)
    batch = path.request.batch_size
    texts_blob = json.dumps(rows).encode()
    bodies = [
        protocol.encode_text(
            protocol.text_instances([tuple(r) for r in rows[i : i + batch]]), path.request
        )
        for i in range(0, len(rows), batch)
    ]

    hst = Request()
    hst.add_model_dir(model_dir, files)
    hst.add_bytes("texts", texts_blob)
    hst.op("env", id="env")
    hst.op("hf_load", id="m")
    hst.op("hf_logits", id="machine", model="m", texts="texts", mode="pair")
    hst.op("hf_logits", id="encoding", model="m", texts="texts", mode="joined", batch=1)
    hst.op("hf_logits", id="batch", model="m", texts="texts", mode="joined", batch=batch)
    in_host = host.run(hst, timeout=7200)

    img = Request()
    img.add_model_dir(model_dir, files)
    img.add_bytes("texts", texts_blob)
    names = [img.add_bytes(f"body/{i}", b) for i, b in enumerate(bodies)]
    img.op("env", id="env")
    img.op("hf_load", id="m")
    img.op("hf_logits", id="environment", model="m", texts="texts", mode="joined", batch=batch)
    img.op("hf_logits", id="environment alone", model="m", texts="texts", mode="pair")
    # The arguments the pod got: the runtime's (--model_name only) and the InferenceService's.
    isvc = sidecar.get("isvc") or {}
    args = ((isvc.get("spec") or {}).get("predictor") or {}).get("model", {}).get("args")
    img.op(
        "hf_serve",
        id="server",
        bodies=names,
        model_name=isvc.get("name", "m"),
        args=args or ["--return_raw_logits"],
    )
    in_image = image.run(img, timeout=7200)

    ok = frame["ok"].to_numpy(dtype=bool)
    served = frame[[f"out_{j}" for j in range(len(classes))]].to_numpy(dtype=np.float64)

    def get(name: str, result: RunnerResult) -> NDArray[np.float64] | None:
        return result.arrays[name].astype(np.float64) if name in result.arrays else None

    values = {
        "machine": get("machine", in_host),
        "encoding": get("encoding", in_host),
        "batch": get("batch", in_host),
        "environment": get("environment", in_image),
        "server": get("server", in_image),
        "deployment": np.where(ok[:, None], served, np.nan),
    }
    out: dict[str, Any] = {"steps": {}, "checks": {}}
    prev = reference
    ref_labels = reference.argmax(axis=1)
    ref_probs = _softmax4(reference)
    contributors: list[str] = []
    failed_at = None
    for name in TEXT_STEPS:
        v = values[name]
        if v is None:
            source = in_image if name in ("environment", "server") else in_host
            out["steps"][name] = {
                "error": source.error(name) or source.error("m") or "not computed"
            }
            failed_at = failed_at or name
            break
        m = ~np.isnan(v).any(axis=1)
        step = _cmp(v[m], prev[m])
        step["label_flips"] = int((v[m].argmax(axis=1) != ref_labels[m]).sum())
        step["prob4_rows_changed"] = int((_softmax4(v[m]) != ref_probs[m]).any(axis=1).sum())
        out["steps"][name] = step
        if step["rows_changed"]:
            contributors.append(name)
        prev = v
    alone = get("environment alone", in_image)
    if alone is not None and values["machine"] is not None:
        out["checks"]["environment alone"] = {
            **_cmp(alone, values["machine"]),
            "label_flips": int((alone.argmax(axis=1) != ref_labels).sum()),
        }
    cause = failed_at or (
        max(contributors, key=lambda n: out["steps"][n]["max_ulp"]) if contributors else None
    )
    dep = out["steps"].get("deployment", {})
    out.update(
        contributors=contributors,
        cause=cause,
        cause_text=TEXT_CAUSES.get(cause or "", "none"),
        failed_at=failed_at,
        explained_in_process=dep.get("rows_changed") == 0,
        path=sidecar["path"],
        dataset=record.dataset,
        model=record.model,
        tier="implementation",
        config_factor=None,
        deployment=path.deployment,
        server=path.server,
        source=path.source,
        method=path.method,
        wire=path.request.wire,
        missing=path.request.missing,
        batch_size=batch,
        rows=len(rows),
        output_kind=sidecar["output_kind"],
        task="text",
        image=(sidecar.get("image") or {}).get("ref"),
        executor=image.describe(),
        env_image=in_image.results.get("env"),
        env_host=in_host.results.get("env"),
        threads={
            "host": in_host.results.get("m", {}).get("torch_threads"),
            "image": in_image.results.get("m", {}).get("torch_threads"),
        },
    )
    cols: dict[str, Any] = {"row_id": frame["row_id"].to_numpy()}
    for j, c in enumerate(classes):
        cols[f"reference_{c}"] = reference[:, j]
        for name, v in values.items():
            if v is not None:
                cols[f"{name}_{c}"] = v[:, j]
    return Walk(out, pd.DataFrame(cols))
