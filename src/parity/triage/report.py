"""RQ2 tables: every triaged run, the case each one falls in, and one walk per case.

A *case* is a cause plus what distinguishes it, read off the walk itself: which step moved the
answer, and what that step saw (the decoder's object array holding ``None``, an FP32 tensor, a
body the server refused, a model the image can't load, the image's scikit-learn). Runs are
grouped by case so the table answers RQ2 directly: for every divergence in RQ1, which stage
explains it, and whether the explanation is complete (the runtime's own model class, called in
process, gives exactly what HTTP returned).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from parity.tables import _md, _present, _ulp
from parity.triage.walk import CAUSES, STEPS
from parity.workspace import Workspace


def records(ws: Workspace) -> list[dict[str, Any]]:
    root = ws.root / "triage"
    return (
        [json.loads(p.read_text()) for p in sorted(root.glob("*/*/*.json"))]
        if root.exists()
        else []
    )


def _first_line(text: str | None) -> str:
    return (text or "").strip().splitlines()[-1][:110] if text else ""


def _what(error: str | None) -> str:
    """An error's type and first clause: ``InvalidInput: Unrecognized request format``.
    MLflow's schema errors print the input first and the reason last, after ``Error:``."""
    if error and "Failed to enforce schema" in error and "Error: " in error:
        kind = error.split(":", 1)[0]
        reason = error.rsplit("Error: ", 1)[1].strip().splitlines()[0][:110]
        return f"{kind}: {reason}"
    # "Can't get attribute 'X' on <module 'a.b' from '/path/a/b.py'>": the module, not its path.
    text = re.sub(r" on <module '([^']+)'[^>]*>?", r" in \1", (error or "").strip())
    return ":".join(_first_line(text).split(":")[:2])


def case(r: dict[str, Any]) -> str:
    """The cause, named by what the walk saw at that step."""
    cause = r.get("cause")
    steps = r.get("steps", {})
    step = steps.get(cause or "", {})
    pkgs = (r.get("env_image") or {}).get("packages") or {}
    if r.get("task") == "text":
        return f"{cause}" if cause else "none"
    if cause is None:
        if any(s.get("noise") for s in steps.values()):
            return "none: within the forest's own thread jitter"
        return "none"
    if cause == "transport":
        if "error" in step:
            why = _what(step["error"])
            if (r.get("decoded") or {}).get("ok"):
                return f"transport: the model refuses what the server decoded ({why})"
            return f"transport: the server refuses every body ({why})"
        decoded = r.get("decoded") or {}
        if decoded.get("rows_failed"):
            why = _what(decoded.get("error"))
            return f"transport: the server refuses some of the bodies ({why})"
        if r.get("wire", "").endswith("fp32"):
            return "transport: an FP32 tensor rounds every feature"
        kinds = (r.get("decoded") or {}).get("object_kinds") or []
        if "NoneType" in kinds:
            return "transport: V1 null becomes None, which imputers don't treat as missing"
        return "transport: decoding"
    if cause == "environment":
        if "error" in step:
            return f"environment: the model can't be loaded ({_what(step['error'])})"
        return (
            f"environment: {r.get('server')} image (scikit-learn {pkgs.get('scikit-learn', '?')})"
        )
    if cause == "batch":
        return f"batch: batch size {r.get('batch_size')} (the model library's own numerics)"
    if cause == "server":
        if "error" in step:
            return f"server: the runtime refuses the request ({_what(step['error'])})"
        return "server: the runtime's method or output"
    if cause == "deployment" and "error" in step:
        return "deployment: " + _first_line(step["error"])
    return f"{cause}: {CAUSES.get(cause, '')}"


def frame(ws: Workspace) -> pd.DataFrame:
    rows = []
    for r in records(ws):
        if r.get("task") == "text":
            continue
        checks = r.get("checks", {})
        flips = 0
        for s in r.get("steps", {}).values():
            if "flips" in s:
                flips = sum(s["flips"].values())
        row = {
            "path": r["path"],
            "dataset": r["dataset"],
            "model": r["model"],
            "control": bool(r.get("control")),
            "tier": r["tier"],
            "config_factor": r.get("config_factor"),
            "deployment": r["deployment"],
            "server": r["server"],
            "source": r["source"],
            "method": r["method"],
            "wire": r["wire"],
            "missing": r["missing"],
            "batch_size": r["batch_size"],
            "rows": r["rows"],
            "cause": r.get("cause"),
            "case": case(r),
            "contributors": ",".join(r.get("contributors") or []),
            "explained_in_process": r.get("explained_in_process"),
            "transport_alone_reproduces": (checks.get("transport alone") or {}).get(
                "reproduces_served"
            ),
            "environment_alone_reproduces": (checks.get("environment alone") or {}).get(
                "reproduces_served"
            ),
            "flips_at_served": flips,
            "executor": (r.get("executor") or {}).get("executor"),
            "image": r.get("image"),
            "cpu_image": ((r.get("env_image") or {}).get("cpu") or {}).get("model"),
            "cpu_host": ((r.get("env_host") or {}).get("cpu") or {}).get("model"),
        }
        for name in STEPS:
            s = r.get("steps", {}).get(name, {})
            row[f"{name}_rows_changed"] = s.get("rows_changed")
            row[f"{name}_max_ulp"] = s.get("max_ulp")
            row[f"{name}_error"] = _first_line(s.get("error"))
        rows.append(row)
    return pd.DataFrame(rows)


def text_frame(ws: Workspace) -> pd.DataFrame:
    rows = []
    for r in records(ws):
        if r.get("task") != "text":
            continue
        row: dict[str, Any] = {
            "dataset": r["dataset"],
            "model": r["model"],
            "batch_size": r["batch_size"],
            "rows": r["rows"],
            "cause": r.get("cause"),
            "contributors": ",".join(r["contributors"]),
            "explained_in_process": r.get("explained_in_process"),
            "torch_image": ((r.get("env_image") or {}).get("packages") or {}).get("torch"),
            "torch_host": ((r.get("env_host") or {}).get("packages") or {}).get("torch"),
            "cpu_image": ((r.get("env_image") or {}).get("cpu") or {}).get("model"),
            "threads_image": (r.get("threads") or {}).get("image"),
            "threads_host": (r.get("threads") or {}).get("host"),
        }
        for name, s in r.get("steps", {}).items():
            for k in ("rows_changed", "max_ulp", "max_abs", "label_flips", "prob4_rows_changed"):
                row[f"{name}_{k}"] = s.get(k)
            row[f"{name}_error"] = _first_line(s.get("error"))
        alone = (r.get("checks") or {}).get("environment alone") or {}
        row["environment_alone_rows_changed"] = alone.get("rows_changed")
        row["environment_alone_max_ulp"] = alone.get("max_ulp")
        rows.append(row)
    return pd.DataFrame(rows)


def _cases(df: pd.DataFrame) -> pd.DataFrame:
    div = df.loc[~df["control"].to_numpy(dtype=bool)]
    out = []
    for name, g in div.groupby("case", sort=False):
        out.append(
            {
                "case (what the walk found)": name,
                "runs": len(g),
                "datasets": len(set(g["dataset"])),
                "models": ", ".join(sorted(set(g["model"]))),
                "servers": ", ".join(
                    sorted(set(g["deployment"] + "/" + g["server"] + "/" + g["source"]))
                ),
                "wires": ", ".join(sorted(set(g["wire"] + "/" + g["missing"]))),
                "explained in process": f"{_count(g['explained_in_process'])}/{len(g)}",
                "decisions flipped": int(g["flips_at_served"].sum()),
            }
        )
    return pd.DataFrame(out).sort_values("runs", ascending=False)


def _count(values: pd.Series) -> int:
    return sum(1 for v in values if v is True or v == 1)


def _walk(r: dict[str, Any]) -> str:
    lines = [
        "| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |",
        "|---|---|---|---|---|---|",
    ]
    for name in STEPS:
        s = r["steps"].get(name)
        if s is None:
            continue
        if "error" in s:
            lines.append(f"| {name} | - | all | - | - | **fails**: `{_first_line(s['error'])}` |")
            continue
        flips = ", ".join(f"{k} {v}" for k, v in s["flips"].items())
        mark = "noise" if s.get("noise") else ("**cause**" if name == r["cause"] else "")
        ulp = "-" if "labels" in s["flips"] else _ulp(s["max_ulp"])  # labels have no ULP
        failed = s.get("rows_failed", 0)
        lines.append(f"| {name} | {s['rows_changed']:,} | {failed:,} | {ulp} | {flips} | {mark} |")
    return "\n".join(lines)


def write(ws: Workspace, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    df = frame(ws)
    tf = text_frame(ws)
    df.to_csv(out / "triage.csv", index=False)
    if not tf.empty:
        tf.to_csv(out / "triage_text.csv", index=False)
    recs = {(r["path"], r["dataset"], r["model"]): r for r in records(ws)}
    parts = [
        "# RQ2: root causes",
        "",
        "Written by `parity triage-report` from the walks `parity triage` stores under "
        "`artifacts/triage/`. Each divergent run of RQ1 is recomputed at every stage between the "
        "validated model and the served answer, inside the image it was served from (by digest: "
        "`docker run` on the laptop, a pod on the cluster), changing one thing per step. See "
        "[docs/design.md §6](../../docs/design.md#6-root-causes-rq2).",
        "",
    ]
    control = df["control"].to_numpy(dtype=bool)
    div, ctl = df.loc[~control], df.loc[control]
    parts += [
        "## 1. Every divergence, by cause",
        "",
        f"{len(div)} divergent runs triaged. *Explained in process*: the runtime's own model "
        "class, called inside the image on the same request bodies, returns exactly what was "
        "served (bit for bit, or within a forest's thread-jitter floor), so nothing between "
        "the model call and the client (HTTP, the pod, Knative, Istio, the node) adds to it.",
        "",
        _md(_cases(df)),
        "",
        "## 2. Controls",
        "",
        f"{len(ctl)} runs RQ1 found faithful, walked the same way. The walk must find no cause "
        f"in them: it found {sum(1 for c in ctl['cause'] if not isinstance(c, str))} "
        "without a cause.",
        "",
    ]
    caused = [isinstance(c, str) for c in ctl["cause"]]
    if any(caused):
        parts += [_md(pd.DataFrame(ctl.loc[caused, ["path", "dataset", "model", "case"]])), ""]
    parts += ["## 3. One walk per case", ""]
    for name, g in div.groupby("case", sort=False):
        # A REST run when the case has one: `parity repro` can then reproduce the example.
        g = pd.DataFrame(g).assign(grpc=g["wire"].str.startswith("grpc"))
        first = g.sort_values(by=["grpc", "deployment", "source", "dataset"]).iloc[0]
        r = recs[(first["path"], first["dataset"], first["model"])]
        checks = r.get("checks", {})
        alone = []
        for c in ("transport alone", "environment alone"):
            v = checks.get(c) or {}
            if v.get("reproduces_served"):
                alone.append(f"*{c}* reproduces the served answer")
        parts += [
            f"### {name}",
            "",
            f"`{r['path']}`, {r['dataset']}/{r['model']} ({r['rows']:,} rows; image "
            f"`{(r.get('image') or '').split('/')[-1]}`; triaged by "
            f"{(r.get('executor') or {}).get('executor')}). "
            + ("; ".join(alone) + "." if alone else ""),
            "",
            _walk(r),
            "",
        ]
        if r.get("server") == "kserve" and r.get("wire") in ("v1", "v2-fp64", "v2-fp32"):
            parts += [
                "One row, one request: "
                f"`parity repro -p {r['path']} -d {r['dataset']} -m {r['model']} --check`.",
                "",
            ]
    parts += ["## 4. Where triage ran", ""]
    where = pd.DataFrame(df.groupby(["executor", "cpu_image"], dropna=False).size())
    where = where.rename(columns={0: "runs"}).reset_index()
    parts += [_md(where), ""]
    if not tf.empty:
        parts += [
            "## 5. The text classifiers",
            "",
            "Logits walked from the reference (one example per pass, a pair tokenized as a "
            "pair, laptop CPU) to what the InferenceService returned. *rows changed* and *max "
            "ULP* compare each step with the one before; *label flips* and *rows past rounding* "
            "(the four-decimal probabilities) compare with the reference.",
            "",
        ]
        for _, t in tf.sort_values(["dataset", "batch_size"]).iterrows():
            parts.append(
                f"**{t['dataset']}, batch {t['batch_size']}** "
                f"(torch {t['torch_host']} → {t['torch_image']}; "
                f"{t['cpu_image']}, {t['threads_image']} torch threads in the image)"
            )
            parts.append("")
            lines = [
                "| step | rows changed | max ULP | max abs | label flips | rows past rounding |",
                "|---|---|---|---|---|---|",
            ]
            for name in ("machine", "encoding", "batch", "environment", "server", "deployment"):
                if not _present(t.get(f"{name}_rows_changed")):
                    err = t.get(f"{name}_error") or ""
                    lines.append(f"| {name} | - | - | - | - | {err} |")
                    continue
                lines.append(
                    f"| {name} | {int(t[f'{name}_rows_changed'])} | {int(t[f'{name}_max_ulp'])} "
                    f"| {t[f'{name}_max_abs']:.1e} | {int(t[f'{name}_label_flips'])} "
                    f"| {int(t[f'{name}_prob4_rows_changed'])} |"
                )
            parts += ["\n".join(lines), ""]
    target = out / "tables.md"
    target.write_text("\n".join(parts) + "\n")
    return target
