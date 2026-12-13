"""RQ4: which checks catch which serving faults, and how large a golden set the gate needs.

Every fault instance is a deployment that serves a validated model wrongly in one way. Two
populations:

  recorded   the served runs from RQ1, each classed by the fault a team would name
             (``consequence.fault``): labels instead of scores, an FP32 tensor, the NaN token,
             V1 null into an imputer, MLServer's older scikit-learn (version skew), a model the
             runtime can't load; and the faithful runs as controls
  injected   served here, through the KServe 0.17.0 image the charm's ServingRuntime runs:
             ``permuted``, the two most correlated numeric features swapped in the request (the
             column mix-up hardest to see in the scores); ``stale``, a retrain that was never
             validated (another seed, 90% of the training rows) deployed in place of the
             validated model

Each instance is judged by the checks teams run today and by the gate:

  smoke      the first golden row gets an answer
  schema     ... with the expected number of finite outputs per row
  mae@t      every row answered and mean |served - validated| <= t, for t in TOLERANCES
  exact      every row answered with the validated score, bit for bit
  gate       every row gets the validated decision at every frozen operating point

A check *catches* a fault when it fails. A fault that changes no decision should pass: a check
that fails it raises a false alarm.

The gate catches, by definition, every fault that changes a decision on its own golden set. The
question that is not circular is how large the golden set must be: a fault that changes F of N
rows is in a uniform m-row golden set with probability 1 - C(N-F, m) / C(N, m).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd

from parity import bundles, datasets, gate, models
from parity.compare import _base, served_runs
from parity.config import Corpus, ModelKind, TabularDataset
from parity.consequence import FAULTS, fault
from parity.imagecheck import score_method
from parity.serving import container, staging
from parity.serving.runtimes import RUNTIMES, ImageSource
from parity.tables import _md
from parity.workspace import ModelRecord, Workspace

TOLERANCES = (1e-2, 1e-3, 1e-4)
GOLDEN_SIZES = (100, 200, 500, 1000, 2000)
CHECKS = ("smoke", "schema", *(f"mae@{t:g}" for t in TOLERANCES), "exact", "gate")

INJECTED: dict[str, str] = {
    "permuted": "two similar features swapped in the request",
    "stale": "an unvalidated retrain deployed in place of the validated model",
}
LABELS = {**FAULTS, **INJECTED}

Log = Callable[[str], None]


def caught(report: gate.Report) -> dict[str, bool]:
    """Which checks fail (catch the fault) on this report."""
    out = {"smoke": not report.checks["smoke"], "schema": not report.checks["schema"]}
    for t in TOLERANCES:
        ok = report.mae is not None and report.rows_failed == 0 and report.mae <= t
        out[f"mae@{t:g}"] = not ok
    out["exact"] = report.rows_failed > 0 or report.rows_moved > 0
    out["gate"] = not report.passed
    return out


def instance(report: gate.Report, **columns: Any) -> dict[str, Any]:
    return {
        **columns,
        "rows": report.rows,
        "rows_failed": report.rows_failed,
        "rows_changed": report.rows_changed,
        "mae": report.mae,
        "max_abs": report.max_abs,
        **{f"flips_{k}": p.flips for k, p in report.operating_points.items()},
        **{f"caught_{k}": v for k, v in caught(report).items()},
    }


def detection(n: int, changed: int, m: int) -> float:
    """P(a uniform m-row sample of n rows includes at least one of ``changed`` rows):
    1 - C(n - changed, m) / C(n, m)."""
    if changed <= 0:
        return 0.0
    if m > n - changed:
        return 1.0
    log_miss = (
        math.lgamma(n - changed + 1)
        - math.lgamma(n - changed - m + 1)
        - math.lgamma(n + 1)
        + math.lgamma(n - m + 1)
    )
    return 1.0 - math.exp(log_miss)


# ---------------------------------------------------------------------------- recorded


def recorded(ws: Workspace, triage: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per full tabular served run (batches of 32, the whole golden set)."""
    records = ws.read_index()
    causes: dict[tuple[str, str, str], dict[str, Any]] = {}
    if triage is not None:
        for row in triage.to_dict("records"):
            causes[(row["path"], row["dataset"], row["model"])] = row
    cache: dict[str, gate.Bundle] = {}
    out = []
    for sidecar, parquet in served_runs(ws):
        rec = sidecar["record"]
        if rec.get("task", "tabular") != "tabular":
            continue
        base = _base(sidecar)
        if base["batch_size"] != 32 or base["rows_limit"] is not None:
            continue
        key = f"{rec['dataset']}/{rec['model']}"
        cause = causes.get((base["path"], base["dataset"], base["model"]), {})
        row = {"case": cause.get("case"), "config_factor": base["config_factor"]}
        columns = {
            "origin": "recorded",
            "path": base["path"],
            "dataset": base["dataset"],
            "model": base["model"],
        }
        if parquet is None:  # never ready: no answer to any request
            n = records[key].n_golden
            out.append(_never_ready(n, fault=fault({**row, "rows": 0}), **columns))
            continue
        if key not in cache:
            cache[key] = bundles.bundle_for(ws, records[key])
        report = bundles.served_report(cache[key], sidecar, pd.read_parquet(parquet))
        out.append(instance(report, fault=fault({**row, "rows": report.rows}), **columns))
    return pd.DataFrame(out)


def _never_ready(n: int, **columns: Any) -> dict[str, Any]:
    return {
        **columns,
        "rows": n,
        "rows_failed": n,
        "rows_changed": n,
        "mae": None,
        "max_abs": None,
        **{f"caught_{c}": True for c in CHECKS},
    }


# ---------------------------------------------------------------------------- injected


def similar_pair(bundle: gate.Bundle, categorical: list[bool]) -> tuple[int, int]:
    """The two numeric features most correlated on the golden set: the swap a score check is
    least likely to notice, and a plausible mix-up (two bill amounts, two balances)."""
    numeric = [i for i, c in enumerate(categorical) if not c]
    if len(numeric) < 2:
        numeric = list(range(len(categorical)))
    frame = pd.DataFrame(bundle.X[:, numeric])
    corr = frame.corr().abs().to_numpy()
    np.fill_diagonal(corr, -1.0)
    corr = np.nan_to_num(corr, nan=-1.0)
    i, j = np.unravel_index(int(np.argmax(corr)), corr.shape)
    return numeric[int(min(i, j))], numeric[int(max(i, j))]


def permuted(bundle: gate.Bundle, i: int, j: int) -> gate.Bundle:
    X = bundle.X.copy()
    X[:, [i, j]] = X[:, [j, i]]
    return dataclasses.replace(bundle, X=X)


def retrain(
    ws: Workspace,
    corpus: Corpus,
    spec: TabularDataset,
    record: ModelRecord,
    out_dir: Path,
    share: float = 0.9,
) -> Path:
    """The same family retrained with another seed on ``share`` of the training rows, written
    the way its server loads it. Returns the model directory."""
    raw, source = datasets.fetch(spec, ws.cache / "openml")
    ds = datasets.encode(raw, spec, source)
    sp = datasets.split(ds, corpus.splits, corpus.seed, corpus.golden_rows_for(spec))
    seed = datasets.dataset_seed(corpus.seed, spec.name) + 1
    rng = np.random.default_rng(seed)
    train = np.sort(rng.choice(sp.train, size=int(share * len(sp.train)), replace=False))
    kind = cast(ModelKind, record.model)
    model = models.build(kind, ds.categorical, seed=seed, n_jobs=1)
    models.fit(model, kind, ds.X[train], ds.y[train], ds.categorical)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.iterdir():
        old.unlink()
    if record.flavor == "xgboost":
        cast(Any, model).get_booster().save_model(str(out_dir / "model.ubj"))
    elif record.flavor == "lightgbm":
        cast(Any, model).booster_.save_model(str(out_dir / "model.bst"))
    else:
        joblib.dump(model, out_dir / "model.joblib")
    return out_dir


def serve_and_check(
    image: str, record: ModelRecord, model_dir: Path, bundle: gate.Bundle
) -> gate.Report:
    rt = RUNTIMES[record.runtime]
    name = f"{record.dataset}-{record.model}"
    method = score_method(rt)
    server = container.ServerContainer(
        image=image,
        args=rt.args(name, method),
        env=rt.env(method),
        model_dir=model_dir,
        grpc_port_in=rt.grpc_port,
    )
    with server:
        server.wait_ready(name)
        return gate.check(bundle, server.base_url, name)


def injected(
    ws: Workspace,
    corpus: Corpus,
    *,
    source: ImageSource = "upstream",
    kinds: tuple[str, ...] = ("permuted", "stale"),
    keys: list[str] | None = None,
    log: Log = print,
) -> pd.DataFrame:
    specs = {s.name: s for s in corpus.datasets}
    out = []
    for record in ws.read_index().values():
        if record.task != "tabular" or (keys is not None and record.key not in keys):
            continue
        rt = RUNTIMES[record.runtime]
        image = rt.images[source]
        bundle = bundles.bundle_for(ws, record)
        staged = staging.load_staged(record, ws)
        columns = {"dataset": record.dataset, "model": record.model}
        if "permuted" in kinds:
            categorical = _categorical(ws, record)
            i, j = similar_pair(bundle, categorical)
            pair = f"{bundle.feature_names[i]} <-> {bundle.feature_names[j]}"
            report = serve_and_check(image, record, Path(staged.path), permuted(bundle, i, j))
            row = instance(report, fault="permuted", origin="injected", detail=pair, **columns)
            out.append({**row, "path": f"container.kserve.{source}.{score_method(rt)}"})
            log(f"{record.key} permuted ({pair}): {_short(report)}")
        if "stale" in kinds:
            model_dir = retrain(
                ws, corpus, specs[record.dataset], record, ws.root / "faults" / record.key
            )
            report = serve_and_check(image, record, model_dir, bundle)
            detail = "another seed, 90% of the training rows"
            row = instance(report, fault="stale", origin="injected", detail=detail, **columns)
            out.append({**row, "path": f"container.kserve.{source}.{score_method(rt)}"})
            log(f"{record.key} stale: {_short(report)}")
    return pd.DataFrame(out)


def _categorical(ws: Workspace, record: ModelRecord) -> list[bool]:
    import json

    schema = json.loads((ws.corpus_dir(record.dataset) / "schema.json").read_text())
    return [bool(c) for c in schema["categorical"]]


def _short(report: gate.Report) -> str:
    flips = " / ".join(str(p.flips) for p in report.operating_points.values())
    mae = "-" if report.mae is None else f"{report.mae:.1e}"
    return f"{'pass' if report.passed else 'FAIL'}, flips {flips}, MAE {mae}"


# ---------------------------------------------------------------------------- tables


def _where(frame: pd.DataFrame, mask: Any) -> pd.DataFrame:
    return pd.DataFrame(frame.loc[mask])


def check_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per fault, split by whether it changed a decision: how many instances each check fails."""
    out = []
    for name, label in LABELS.items():
        g = _where(frame, frame["fault"] == name)
        for changes in (True, False):
            h = _where(g, (g["rows_changed"] > 0) == changes)
            if h.empty:
                continue
            row: dict[str, Any] = {
                "fault": label,
                "decisions": "changed" if changes else "unchanged",
                "instances": len(h),
            }
            for c in CHECKS:
                k = int(h[f"caught_{c}"].astype(bool).sum())
                cell = f"{k}/{len(h)}"
                row[c] = f"**{cell}**" if (k > 0) != changes else cell  # a miss or false alarm
            out.append(row)
    return pd.DataFrame(out)


def totals(frame: pd.DataFrame) -> pd.DataFrame:
    """Faults that changed a decision caught, and faults that changed none failed (false
    alarms), per check."""
    changed = _where(frame, frame["rows_changed"] > 0)
    clean = _where(frame, frame["rows_changed"] == 0)
    out = []
    for c in CHECKS:
        hits = int(changed[f"caught_{c}"].astype(bool).sum())
        alarms = int(clean[f"caught_{c}"].astype(bool).sum())
        hit_share = hits / max(len(changed), 1)
        alarm_share = alarms / max(len(clean), 1)
        out.append(
            {
                "check": c,
                f"catches (of {len(changed)} that change a decision)": f"{hits} ({hit_share:.0%})",
                f"false alarms (of {len(clean)} that change none)": f"{alarms} ({alarm_share:.0%})",
            }
        )
    return pd.DataFrame(out)


def rows_for(n: int, changed: int, p: float = 0.95) -> int:
    """The smallest uniform golden set that includes a changed row with probability ``p``."""
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi) // 2
        if detection(n, changed, mid) >= p:
            hi = mid
        else:
            lo = mid + 1
    return lo


def size_table(frame: pd.DataFrame, sizes: tuple[int, ...] = GOLDEN_SIZES) -> pd.DataFrame:
    """For the instances that change a decision but answer every request (a refusal is caught
    by any golden set): the share of rows changed, the golden rows needed to catch the instance
    with 95% probability, and the mean probability at each size."""
    g = _where(frame, (frame["rows_changed"] > 0) & (frame["rows_failed"] == 0))
    out = []
    for name, label in LABELS.items():
        h = _where(g, g["fault"] == name)
        if h.empty:
            continue
        pairs = list(zip(h["rows"].astype(int), h["rows_changed"].astype(int), strict=True))
        share = np.array([f / n for n, f in pairs])
        need = np.array([rows_for(n, f) for n, f in pairs])
        row: dict[str, Any] = {
            "fault": label,
            "instances": len(h),
            "rows changed: median (min)": f"{np.median(share):.2%} ({share.min():.3%})",
            "rows for 95%: median (max)": f"{int(np.median(need)):,} ({int(need.max()):,})",
        }
        for m in sizes:
            row[f"m = {m:,}"] = f"{np.mean([detection(n, f, m) for n, f in pairs]):.0%}"
        out.append(row)
    return pd.DataFrame(out)


def markdown(frame: pd.DataFrame) -> str:
    rec = _where(frame, frame["origin"] == "recorded")
    inj = _where(frame, frame["origin"] == "injected")
    sections = [
        "# The gate against the checks teams run (RQ4): tables",
        "Generated by `parity faults` from `faults.csv` next to this file. Interpretation: the "
        "README and [docs/design.md](../../docs/design.md) §8.",
        f"{len(frame):,} fault instances: {len(rec):,} recorded serving runs (RQ1, batches of "
        f"32, the whole golden set) and {len(inj):,} injected here. A check *catches* a fault "
        "when it fails. Bold marks a miss (a fault that changed decisions passed) or a false "
        "alarm (a fault that changed none failed).",
        "## 1. Which check catches which fault",
        _md(check_table(frame)),
        "## 2. In total",
        _md(totals(frame)),
        "## 3. How large a golden set the gate needs",
        "The gate sees a fault when its golden set holds one changed row. For the instances that "
        "change a decision and answer every request: the uniform golden set that holds one with "
        "95% probability, and the mean probability that a golden set of m rows does (exact, "
        "hypergeometric).",
        _md(size_table(frame)),
    ]
    if not inj.empty and "detail" in inj.columns:
        perm = _where(inj, inj["fault"] == "permuted")
        pairs = pd.DataFrame(perm.drop_duplicates(subset=["dataset"]))
        pairs = pd.DataFrame({"dataset": pairs["dataset"], "features swapped": pairs["detail"]})
        sections += ["Features swapped by the permutation fault:", _md(pairs)]
    return "\n\n".join(sections) + "\n"


def write(frame: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / "faults.csv", index=False)
    path = out_dir / "tables.md"
    path.write_text(markdown(frame))
    return path
