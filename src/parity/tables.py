"""Render the comparison as the tables in results/serving/.

Inputs are the comparator's frame (one row per served run), the upstream-vs-rock frame, the
image probes in the workspace, and the compatibility probes. Outputs are CSV files (for the
paper and for anyone re-analysing) and one Markdown file of tables a reader can check in a
minute. Prose that interprets the numbers lives in the README and docs/design.md, not here,
so regenerating the tables never rewrites an argument.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from parity.serving.harness import image_cache_path
from parity.serving.runtimes import RUNTIMES
from parity.workspace import Workspace

FAMILIES = ["lr", "rf", "hgb", "xgb", "lgbm"]
DATASETS = [
    "credit-g",
    "bank-marketing",
    "credit-default",
    "give-me-some-credit",
    "adult",
    "creditcard-fraud",
]
PACKAGES = ["numpy", "scipy", "scikit-learn", "xgboost", "lightgbm", "kserve", "orjson"]


def _md(frame: pd.DataFrame) -> str:
    """A GitHub Markdown table (no tabulate dependency)."""
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def _present(v: Any) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _ulp(n: int) -> str:
    """A ULP count is only informative when small; past a million, the absolute Δ says more."""
    return str(n) if n < 1_000_000 else f"{n:.1e}"


def _sci(x: float) -> str:
    return "0" if x == 0 else f"{x:.1e}"


# ---------------------------------------------------------------------------- images


def images_frame(ws: Workspace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    ref = next(iter(sorted((ws.root / "reference").glob("*/*.json"))), None)
    if ref is not None:
        env = json.loads(ref.read_text())["environment"]
        blas = next((p for p in env["threadpools"] if p.get("internal_api") == "openblas"), {})
        rows.append(
            {
                "build": "reference (uv lock)",
                "image": "-",
                "digest": "-",
                "os": "host (uv venv)",
                "python": env["python"],
                **{p: env["packages"].get(p, "-") for p in PACKAGES},
                "openblas": blas.get("version", "-"),
                "user": "-",
            }
        )
    for rt in RUNTIMES.values():
        for source, ref_name in rt.images.items():
            path = image_cache_path(ws, ref_name)
            if not path.exists():
                continue
            info = json.loads(path.read_text())
            env = info["environment"]
            digests = info.get("repo_digests") or ["@-"]
            rows.append(
                {
                    "build": f"{rt.name} {source}",
                    "image": ref_name.removeprefix("docker.io/"),
                    "digest": digests[0].split("@", 1)[1][:19],
                    "os": (env.get("os_release") or {}).get("PRETTY_NAME", "-"),
                    "python": env["python"],
                    **{p: env["packages"].get(p, "-") for p in PACKAGES},
                    "openblas": (env.get("numpy_blas") or {}).get("version", "-"),
                    "user": info.get("user") or "root",
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- RQ1 headline


def _where(frame: pd.DataFrame, mask: Any) -> pd.DataFrame:
    """Boolean selection, typed as a DataFrame (pandas-stubs can't tell for ``frame[mask]``)."""
    return pd.DataFrame(frame.loc[mask])


def _cell(group: pd.DataFrame) -> str:
    """'18/18 identical' or '12 identical + 6 jitter', with divergent and failed runs called out
    (a failed run answered no row at all)."""
    n = len(group)
    if n == 0:
        return ""
    failed = int((group["rows_ok"] == 0).sum())
    identical = int((group["rows_differing"] == 0).sum())
    divergent = int(group["divergent"].sum()) - failed
    jitter = n - identical - divergent - failed
    parts = [f"{identical}/{n} identical"] if identical == n else [f"{identical} identical"]
    if jitter:
        parts.append(f"{jitter} jitter")
    if divergent:
        parts.append(f"**{divergent} divergent**")
    if failed:
        parts.append(f"**{failed} failed**")
    return " + ".join(parts)


# Where a run was served: (deployment, server, source) and how the table names it.
GROUPS: list[tuple[tuple[str, str, str], str]] = [
    (("container", "kserve", "upstream"), "container, KServe server, upstream image"),
    (("container", "kserve", "rock"), "container, KServe server, rock (kserve-operators main)"),
    (("container", "kserve", "rock-stable"), "container, KServe server, rock (CKF 1.11)"),
    (("isvc", "kserve", "rock-stable"), "InferenceService, default protocol: KServe server"),
    (("isvc", "mlserver", "upstream"), "InferenceService, protocolVersion v2: MLServer 1.5.0"),
]


def _faithful_b32(cmp: pd.DataFrame) -> pd.DataFrame:
    """Implementation-tier runs over the whole golden set at batch size 32."""
    return _where(
        cmp,
        (cmp["tier"] == "implementation")
        & (cmp["batch_size"] == 32)
        & cmp["rows_limit"].isna()
        & (cmp["output_kind"] != "label")
        & cmp["model"].isin(FAMILIES),
    )


def headline(cmp: pd.DataFrame) -> pd.DataFrame:
    impl = _faithful_b32(cmp)
    rows: list[dict[str, Any]] = []
    for (deployment, server, source), label in GROUPS:
        g = _where(
            impl,
            (impl["deployment"] == deployment)
            & (impl["server"] == server)
            & (impl["source"] == source),
        )
        if g.empty:
            continue
        row: dict[str, Any] = {"served by": label, "wires": ", ".join(sorted(set(g["wire"])))}
        for family in FAMILIES:
            row[family] = _cell(_where(g, g["model"] == family))
        flips = g[[f"flips_{p}" for p in ("fixed", "cost", "budget")]].fillna(0).to_numpy().sum()
        row["decision flips"] = int(flips)
        row["rows compared"] = f"{int(g['rows_ok'].sum()):,}"
        rows.append(row)
    return pd.DataFrame(rows)


def difference_detail(cmp: pd.DataFrame) -> pd.DataFrame:
    """Implementation-tier runs where any score differs, with the noise floor beside them."""
    impl = _faithful_b32(cmp)
    impl = _where(impl, impl["rows_differing"] > 0)
    rows: list[dict[str, Any]] = []
    for _, r in impl.iterrows():
        floor = (
            f"{int(r['noise_floor_rows'])} / {int(r['noise_floor_ulp'])}"
            if _present(r["noise_floor_ulp"])
            else "none (deterministic)"
        )
        rows.append(
            {
                "dataset": r["dataset"],
                "model": r["model"],
                "served by": f"{r['deployment']} {r['server']} {r['source']}",
                "wire": str(r["wire"]).upper(),
                "rows differing": f"{int(r['rows_differing']):,} / {int(r['rows_ok']):,}",
                "max ULP": _ulp(int(r["max_ulp"])),
                "largest abs Δscore": _sci(float(r["max_abs_diff"])),
                "jitter floor (rows / ULP, 50 calls)": floor,
                "flips (fixed / cost / budget)": " / ".join(
                    str(int(r[f"flips_{p}"])) for p in ("fixed", "cost", "budget")
                ),
                "verdict": "**divergent**" if bool(r["divergent"]) else "within jitter",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- upstream vs rock


def rock_agreement(agree: pd.DataFrame) -> pd.DataFrame:
    if agree.empty:
        return agree
    rows: list[dict[str, Any]] = []
    for build in ("rock", "rock-stable"):
        for family in FAMILIES:
            for method in ("predict", "proba", "native"):
                g = _where(
                    agree,
                    (agree["build"] == build)
                    & (agree["model"] == family)
                    & (agree["method"] == method),
                )
                if g.empty:
                    continue
                rows.append(
                    {
                        "build": build,
                        "model": family,
                        "method": method,
                        "runs": len(g),
                        "rows compared": f"{int(g['rows_compared'].sum()):,}",
                        "rows bit-identical": f"{int(g['rows_bit_identical'].sum()):,}",
                        "largest difference": _sci(float(g["max_abs_diff"].fillna(0).max())),
                        "failed on one image only": int(
                            g["failed_upstream_only"].sum() + g["failed_build_only"].sum()
                        ),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- configuration


def semantics(cmp: pd.DataFrame, policy: str) -> pd.DataFrame:
    lab = _where(
        cmp,
        (cmp["config_factor"] == "predict-default")
        & (cmp["source"] == "upstream")
        & (cmp["wire"] == "v2-fp64")
        & (cmp["missing"] == "null"),
    )
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        g = _where(lab, lab["dataset"] == dataset)
        if g.empty:
            continue
        row: dict[str, Any] = {"dataset": dataset}
        for family in ("lr", "rf", "hgb"):
            m = _where(g, g["model"] == family)
            row[family] = _pct(float(m[f"semantics_{policy}"].iloc[0])) if len(m) else ""
        rows.append(row)
    return pd.DataFrame(rows)


def label_fidelity(cmp: pd.DataFrame) -> tuple[int, int, list[str]]:
    lab = _where(cmp, cmp["config_factor"] == "predict-default")
    bad = _where(lab, lab["label_vs_predict_rows"].fillna(0) > 0)
    where = [
        f"{r['dataset']}/{r['model']} {r['source']} {str(r['wire']).upper()} "
        f"({int(r['label_vs_predict_rows'])})"
        for _, r in bad.iterrows()
    ]
    return int(lab["label_vs_predict_rows"].fillna(0).sum()), int(lab["rows_ok"].sum()), where


def fp32(cmp: pd.DataFrame) -> pd.DataFrame:
    f = _where(
        cmp,
        (cmp["config_factor"] == "fp32")
        & (cmp["output_kind"] != "label")
        & (cmp["source"] == "upstream"),
    )
    rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        fam = _where(f, f["model"] == family)
        if fam.empty:
            continue
        moved = _where(fam, fam["beyond_noise_floor"].astype(bool))
        row: dict[str, Any] = {
            "model": family,
            "datasets where scores move": f"{len(moved)}/{len(fam)}",
            "rows moved": f"{int(moved['rows_differing'].sum()):,} / {int(fam['rows_ok'].sum()):,}",
            "largest abs Δscore": _sci(float(moved["max_abs_diff"].max())) if len(moved) else "0",
            "largest relative Δ": _sci(float(moved["max_rel_diff"].max())) if len(moved) else "0",
        }
        for p in ("fixed", "cost", "budget"):
            row[f"flips @{p}"] = int(fam[f"flips_{p}"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def fp32_movers(cmp: pd.DataFrame) -> pd.DataFrame:
    """Tree models whose scores FP32 moved: the input rounding changed a branch."""
    f = _where(
        cmp,
        (cmp["config_factor"] == "fp32")
        & (cmp["model"] != "lr")
        & cmp["beyond_noise_floor"].fillna(False).astype(bool),
    )
    rows = [
        {
            "dataset": r["dataset"],
            "model": r["model"],
            "image": r["source"],
            "rows moved": f"{int(r['rows_differing']):,} / {int(r['rows_ok']):,}",
            "largest abs Δscore": _sci(float(r["max_abs_diff"])),
        }
        for _, r in f.iterrows()
    ]
    return pd.DataFrame(rows)


def fp32_flips(cmp: pd.DataFrame) -> pd.DataFrame:
    f = _where(cmp, (cmp["config_factor"] == "fp32") & (cmp["output_kind"] != "label"))
    flips = f[["flips_fixed", "flips_cost", "flips_budget"]].sum(axis=1)
    hit = _where(f, flips > 0)
    if hit.empty:
        return pd.DataFrame()
    cols = ["dataset", "model", "source", "rows_ok", "flips_fixed", "flips_cost", "flips_budget"]
    return pd.DataFrame(hit[cols])


def nan_token(cmp: pd.DataFrame) -> pd.DataFrame:
    n = _where(cmp, cmp["config_factor"] == "nan-token")
    rows: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for wire in ("v1", "v2-fp64"):
            for source in ("upstream", "rock"):
                g = _where(
                    n, (n["dataset"] == dataset) & (n["wire"] == wire) & (n["source"] == source)
                )
                if g.empty:
                    continue
                rows.append(
                    {
                        "dataset": dataset,
                        "wire": wire.upper(),
                        "image": source,
                        "runs": len(g),
                        "rows refused": f"{int(g['rows_failed'].sum()):,} / "
                        f"{int(g['rows'].sum()):,}",
                        "score differences beyond jitter": int(
                            g.loc[
                                g["beyond_noise_floor"].fillna(False).astype(bool), "rows_differing"
                            ].sum()
                        ),
                    }
                )
    return pd.DataFrame(rows)


def compat_summary(compat: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for probe in dict.fromkeys(compat["probe"]):
        g = _where(compat, compat["probe"] == probe)
        first = g.iloc[0]
        by_image = {str(r["image"]): str(r["outcome"]) for _, r in g.iterrows()}
        detail = str(first["detail"]) if pd.notna(first["detail"]) else ""
        detail = re.sub(r"^\S+Z \[\w+\] ", "", detail)  # Pebble's timestamp and service prefix
        rows.append(
            {
                "probe": probe,
                "logged with": first["logged with"],
                "server": first["server"],
                "files it accepts": first["files the server accepts"]
                if pd.notna(first.get("files the server accepts"))
                else "-",
                "upstream": by_image.get("upstream", "-"),
                "rock": by_image.get("rock", "-"),
                "why": (detail[:110] + "…") if len(detail) > 110 else detail,
            }
        )
    return pd.DataFrame(rows)


def declarations(cmp: pd.DataFrame) -> pd.DataFrame:
    """What each way of declaring an InferenceService got: which server, and how its answers
    compare with the model's own predict() and the validated decisions."""
    isvc = _where(cmp, (cmp["deployment"] == "isvc") & cmp["rows_limit"].isna())
    labels = {
        "kserve": "default protocol (v1)",
        "mlserver": "protocolVersion: v2",
        "mlserver-mlflow": "modelFormat: mlflow",
    }
    rows: list[dict[str, Any]] = []
    for server, declared in labels.items():
        for family in FAMILIES:
            g = _where(isvc, (isvc["server"] == server) & (isvc["model"] == family))
            if g.empty:
                continue
            lab = _where(g, (g["output_kind"] == "label") & (g["wire"] == "v2-fp64"))
            if server == "kserve":
                lab = _where(g, (g["output_kind"] == "label") & (g["wire"] == "v1"))
            sco = _where(g, (g["output_kind"] != "label") & (g["wire"] == "v2-fp64"))
            # Served = the declaration's main wire answered (an FP32 refusal is section 7's).
            main = _where(g, g["wire"] == ("v1" if server == "kserve" else "v2-fp64"))
            n_models = main["dataset"].nunique()
            failed = n_models - _where(main, main["rows_ok"] > 0)["dataset"].nunique()
            rows.append(
                {
                    "declared as": declared,
                    "model": family,
                    "served by": str(g["runtime"].iloc[0]),
                    "datasets served": f"{n_models - failed}/{n_models}",
                    "labels != own predict()": (
                        f"{int(lab['label_vs_predict_rows'].fillna(0).sum()):,} / "
                        f"{int(lab['rows_ok'].sum()):,}"
                        if not lab.empty
                        else "-"
                    ),
                    "scores bit-identical": (
                        f"{int(sco['rows_bit_identical'].fillna(0).sum()):,} / "
                        f"{int(sco['rows_ok'].sum()):,}"
                        if not sco.empty
                        else "-"
                    ),
                    "decision flips (scores)": int(
                        sco[["flips_fixed", "flips_cost", "flips_budget"]]
                        .fillna(0)
                        .to_numpy()
                        .sum()
                    )
                    if not sco.empty
                    else "-",
                }
            )
    return pd.DataFrame(rows)


def batch_sizes(cmp: pd.DataFrame) -> pd.DataFrame:
    """Batch size 1 against the reference (which scores the whole golden set in one call)."""
    b1 = _where(
        cmp,
        (cmp["tier"] == "implementation")
        & (cmp["batch_size"] == 1)
        & (cmp["output_kind"] != "label"),
    )
    rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        for dataset in DATASETS:
            g = _where(b1, (b1["model"] == family) & (b1["dataset"] == dataset))
            if g.empty:
                continue
            moved = _where(g, g["beyond_noise_floor"].fillna(False).astype(bool))
            rows.append(
                {
                    "model": family,
                    "dataset": dataset,
                    "runs (wires)": len(g),
                    "rows per run": int(g["rows"].max()),
                    "runs beyond noise floor": len(moved),
                    "rows moved (max over wires)": int(moved["rows_differing"].max())
                    if len(moved)
                    else 0,
                    "max ULP": _ulp(int(moved["max_ulp"].max())) if len(moved) else "0",
                    "flips": int(
                        g[["flips_fixed", "flips_cost", "flips_budget"]].fillna(0).to_numpy().sum()
                    ),
                }
            )
    return pd.DataFrame(rows)


def text_runs(cmp: pd.DataFrame) -> pd.DataFrame:
    """The text classifiers on huggingfaceserver, by output and batch size."""
    t = _where(cmp, ~cmp["model"].isin(FAMILIES))
    rows: list[dict[str, Any]] = []
    for _, r in t.sort_values(["dataset", "method", "batch_size"]).iterrows():
        kind = str(r["output_kind"])
        rows.append(
            {
                "model": r["dataset"],
                "output": {"label": "label", "proba": "probabilities", "logits": "logits"}[kind],
                "batch": int(r["batch_size"]),
                "rows": f"{int(r['rows_ok']):,} / {int(r['rows']):,}",
                "label flips": int(r["label_flips"]) if _present(r.get("label_flips")) else "-",
                "bit-identical": f"{int(r['rows_bit_identical']):,}"
                if _present(r.get("rows_bit_identical"))
                else "-",
                "max ULP (float32)": _ulp(int(r["max_ulp"]))
                if kind == "logits" and _present(r.get("max_ulp"))
                else "-",
                "largest abs Δ": _sci(float(r["max_abs_diff"]))
                if _present(r.get("max_abs_diff"))
                else "-",
                "rows beyond 4-decimal rounding": int(r["rows_beyond_rounding"])
                if kind == "proba" and _present(r.get("rows_beyond_rounding"))
                else "-",
            }
        )
    return pd.DataFrame(rows)


def cluster_images(cmp_sidecars: list[dict[str, Any]]) -> pd.DataFrame:
    """The images the InferenceServices actually ran, from the probe run inside each pod."""
    seen: dict[str, dict[str, Any]] = {}
    for sc in cmp_sidecars:
        pod = (sc.get("isvc") or {}).get("pod") or {}
        env = pod.get("environment")
        image = (pod.get("kserve-container") or {}).get("image_id") or ""
        if not env or image in seen:
            continue
        pk = env.get("packages", {})
        seen[image] = {
            "runtime": sc.get("runtime"),
            "image": image.removeprefix("docker.io/")[:70],
            "os": (env.get("os_release") or {}).get("PRETTY_NAME", "-"),
            "python": env.get("python"),
            **{
                p: pk.get(p, "-")
                for p in (*PACKAGES, "mlserver", "mlflow", "torch", "transformers")
            },
        }
    return pd.DataFrame(list(seen.values()))


# ---------------------------------------------------------------------------- assemble


def write(
    ws: Workspace,
    cmp: pd.DataFrame,
    agree: pd.DataFrame,
    compat: pd.DataFrame | None,
    out: Path,
    sidecars: list[dict[str, Any]] | None = None,
) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    images = images_frame(ws)
    images.to_csv(out / "images.csv", index=False)
    cmp.to_csv(out / "comparison.csv", index=False)
    agree.to_csv(out / "upstream_vs_rock.csv", index=False)
    cluster = cluster_images(sidecars or [])
    if not cluster.empty:
        cluster.to_csv(out / "cluster_images.csv", index=False)

    # The configuration tables keep their original population: containers, the format's KServe
    # server, the whole golden set, batches of 32.
    base = _where(
        cmp,
        (cmp["deployment"] == "container")
        & (cmp["server"] == "kserve")
        & cmp["rows_limit"].isna()
        & (cmp["batch_size"] == 32),
    )
    impl = _faithful_b32(cmp)
    bad, labelled, where = label_fidelity(base)
    sections = [
        "# Serving paths vs the reference: tables",
        "Generated by `parity compare` from the files next to this one. "
        "Interpretation: the README and [docs/design.md](../../docs/design.md).",
        "## 1. What is inside each image",
        "Images run as containers (probed with `docker run`):",
        _md(images),
    ]
    if not cluster.empty:
        sections += [
            "Images the InferenceServices ran on Charmed Kubeflow 1.11 (probed inside the pod):",
            _md(cluster),
        ]
    sections += [
        "## 2. RQ1 headline: implementation tier",
        f"Faithful requests (scores requested, float64 inputs, missing values as `null` or "
        f"native, the whole golden set in batches of 32): {len(impl)} served runs, "
        f"{int((impl['rows_differing'] == 0).sum())} bit-identical to the reference on every "
        f"row, {int(impl['divergent'].sum())} divergent or failed. Each cell counts runs "
        f"(dataset x wire). *Jitter* means scores moved by no more than the forest's own thread "
        f"jitter, measured over 50 in-process calls, with no decision flipped; *failed* means "
        f"the server answered no row.",
        _md(headline(cmp)),
    ]
    detail = difference_detail(cmp)
    if not detail.empty:
        sections += ["Implementation-tier runs where any score differs:", _md(detail)]
    sections += [
        "## 3. Canonical's builds vs the upstream image, served outputs compared directly",
        _md(rock_agreement(agree)),
        "## 4. InferenceServices on Charmed Kubeflow 1.11: what each declaration gets",
        "No runtime named, as a user declares one. `labels != own predict()` compares served "
        "classes with the model's own `predict()` in the training environment; scores are "
        "`predict_proba` (KServe server with `PREDICT_PROBA`, MLServer when asked by name).",
        _md(declarations(cmp)),
        "## 5. Batch size 1",
        "The first 1,000 golden rows (all 200 for credit-g), one row per request, over V1, V2 "
        "FP64 and gRPC FP64 (upstream image). The reference scores the whole golden set in one "
        "call; a run beyond the noise floor moved scores, even if no decision flipped.",
        _md(batch_sizes(cmp)),
    ]
    text = text_runs(cmp)
    if not text.empty:
        sections += [
            "## 5b. Text classifiers on huggingfaceserver (InferenceServices)",
            "Sentence pairs travel as one string, `premise [SEP] hypothesis` (the server takes no "
            "pairs). The reference scores one example per forward pass; a batch pads every "
            "example to the longest one in it.",
            _md(text),
        ]
    sections += [
        "## 6. Configuration: sklearnserver's default returns `predict()`",
        f"Served labels equal the reference's own `predict()` on "
        f"{labelled - bad:,} of {labelled:,} rows"
        + (f" (the others: {'; '.join(where)}, the V1 `null` divergence above)" if where else "")
        + ". The gap is semantic: the share of rows whose served label differs from the decision "
        "validated at the cost-optimal threshold (upstream image, V2 FP64, so the transport "
        "plays no part):",
        _md(semantics(base, "cost")),
        "At the fixed 0.5 threshold, where `predict()` is supposed to agree, it differs only "
        "where a forest's score is exactly 0.5 (`predict()` breaks the tie towards the "
        "negative class, while the validated rule `score >= t` raises an alert):",
        _md(semantics(base, "fixed")),
        "## 7. Configuration: a tensor declared FP32 (V2 or gRPC, upstream image)",
        _md(fp32(base)),
    ]
    flips = fp32_flips(base)
    if not flips.empty:
        sections += ["Runs where FP32 flipped a decision:", _md(flips)]
    movers = fp32_movers(base)
    if not movers.empty:
        sections += [
            "Tree models whose scores FP32 moved (rounding an input sent a row down another "
            "branch; forest differences within their thread jitter are not counted):",
            _md(movers),
        ]
    sections += [
        "## 8. Configuration: a missing value written as `NaN`",
        _md(nan_token(base)),
    ]
    if compat is not None and not compat.empty:
        compat.to_csv(out / "compatibility.csv", index=False)
        sections += [
            "## 9. Compatibility: artifacts as MLflow logs them by default",
            "Produced by `parity compat`; full details in `compatibility.csv`.",
            _md(compat_summary(compat)),
        ]
    path = out / "tables.md"
    path.write_text("\n\n".join(sections) + "\n")
    return path
