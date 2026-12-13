"""The ``parity`` command line."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from parity import __version__
from parity.config import MODEL_KINDS, Corpus, ModelKind, load_corpus
from parity.serving.runtimes import CPU_LIMIT
from parity.workspace import Workspace

app = typer.Typer(
    no_args_is_help=True,
    help="Decision-level differential testing of model serving.",
    pretty_exceptions_show_locals=False,
)
corpus_app = typer.Typer(no_args_is_help=True, help="Inspect and build the corpus.")
app.add_typer(corpus_app, name="corpus")
gate_app = typer.Typer(
    no_args_is_help=True,
    help="The fidelity gate: check that a deployed model makes the validated decisions.",
)
app.add_typer(gate_app, name="gate")
# Tables are wide; don't squash them to 80 columns when output is piped or logged.
console = Console() if sys.stdout.isatty() else Console(width=200)

CorpusOpt = Annotated[
    Path, typer.Option("--corpus", envvar="PARITY_CORPUS", help="Corpus definition (YAML).")
]
WorkdirOpt = Annotated[
    Path,
    typer.Option(
        "--workdir", "-w", envvar="PARITY_WORKDIR", help="Data, MLflow store and records."
    ),
]
DatasetOpt = Annotated[
    list[str] | None, typer.Option("--dataset", "-d", help="Only these datasets (repeatable).")
]
ModelOpt = Annotated[
    list[str] | None, typer.Option("--model", "-m", help="Only these models (repeatable).")
]
DEFAULT_CORPUS = Path("corpus/corpus.yaml")
DEFAULT_WORKDIR = Path("artifacts")


def _lock_path(corpus_path: Path) -> Path:
    return corpus_path.parent / "corpus.lock.json"


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


@app.callback(invoke_without_command=True)
def main(
    version: Annotated[bool, typer.Option("--version", help="Show the version.")] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Show MLflow's own log messages.")
    ] = False,
) -> None:
    # MLflow logs every model save at INFO and warns on every pickle-based save; the choice of
    # format is deliberate (see build.py), so keep only errors unless asked.
    logging.getLogger("mlflow").setLevel(logging.INFO if verbose else logging.ERROR)
    if version:
        console.print(f"parity {__version__}")
        raise typer.Exit()


@corpus_app.command("show")
def corpus_show(corpus_path: CorpusOpt = DEFAULT_CORPUS) -> None:
    """List the datasets, models and text tasks in the corpus."""
    corpus = load_corpus(corpus_path)
    table = Table(title=f"parity corpus v{corpus.version} (models: {', '.join(corpus.models)})")
    for col in ("name", "source", "positive", "golden", "cost ratio", "licence"):
        table.add_column(col)
    for d in corpus.datasets:
        table.add_row(
            d.name,
            f"OpenML {d.openml_id}",
            d.positive,
            str(corpus.golden_rows_for(d)),
            _fmt(corpus.cost_ratio_for(d), 1),
            d.licence,
        )
    for t in corpus.text:
        table.add_row(
            t.name,
            f"{t.model}@{t.model_revision[:7]}",
            "/".join(t.labels),
            str(corpus.golden_rows_for(t)),
            "-",
            t.licence,
        )
    console.print(table)


def _split_names(corpus: Corpus, names: list[str] | None) -> tuple[list[str], list[str]]:
    if not names:
        return [], []
    tabular = {d.name for d in corpus.datasets}
    text = {t.name for t in corpus.text}
    unknown = [n for n in names if n not in tabular | text]
    if unknown:
        raise typer.BadParameter(f"not in the corpus: {', '.join(unknown)}")
    return [n for n in names if n in tabular], [n for n in names if n in text]


@corpus_app.command("build")
def corpus_build(
    corpus_path: CorpusOpt = DEFAULT_CORPUS,
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    dataset: DatasetOpt = None,
    model: ModelOpt = None,
    text: Annotated[
        bool, typer.Option("--text", help="Also build the transformer classifiers.")
    ] = False,
    update_lock: Annotated[
        bool, typer.Option("--update-lock", help="Accept changes to corpus.lock.json.")
    ] = False,
) -> None:
    """Fetch data, train every model, choose thresholds, log to MLflow, write golden sets."""
    corpus = load_corpus(corpus_path)
    ws = Workspace(workdir)
    tab_names, text_names = _split_names(corpus, dataset)
    kinds: list[ModelKind] | None = None
    if model:
        bad = [m for m in model if m not in MODEL_KINDS]
        if bad:
            raise typer.BadParameter(f"unknown model kinds: {', '.join(bad)}")
        kinds = [m for m in MODEL_KINDS if m in model]

    from parity.build import build_tabular

    if tab_names or not text_names:
        build_tabular(
            corpus,
            ws,
            _lock_path(corpus_path),
            tab_names or None,
            kinds,
            update_lock,
            console.print,
        )
    if text_names or (text and not dataset):
        from parity.text import build_text

        build_text(
            corpus, ws, _lock_path(corpus_path), text_names or None, update_lock, console.print
        )
    console.print(f"MLflow UI: [cyan]mlflow ui --backend-store-uri {ws.tracking_uri}[/]")


@app.command("reference")
def reference_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    dataset: DatasetOpt = None,
    model: ModelOpt = None,
    repeat: Annotated[
        int, typer.Option(min=1, help="Reloads compared bit for bit (self-consistency).")
    ] = 2,
    noise_runs: Annotated[
        int,
        typer.Option(min=1, help="As-logged calls of a non-deterministic model (noise floor)."),
    ] = 50,
) -> None:
    """Reload every logged model from MLflow and record its scores and decisions."""
    from parity import reference

    ws = Workspace(workdir)
    results = reference.run(ws, dataset, model, repeat, console.print, noise_runs)
    table = Table(title="Reference path")
    columns = [
        ("dataset", "dataset"),
        ("model", "model"),
        ("rows", "golden_rows"),
        ("dtype", "score_dtype"),
        ("ROC-AUC", "test_roc_auc"),
        ("AP", "test_ap"),
        ("acc", "accuracy"),
        ("t_cost", "t_cost"),
        ("alerts@cost", "alerts_cost"),
        ("alerts@budget", "alerts_budget"),
        ("predict!=cost", "predict_vs_cost"),
        ("self-consistent", "self_consistent"),
        ("thread jitter (rows/ulp)", "thread_noise"),
    ]
    for header, _ in columns:
        table.add_column(header, justify="right" if header not in ("dataset", "model") else "left")
    for row in reference.summary_rows(results):
        rows, ulp = row["thread_noise_rows"], row["thread_noise_max_ulp"]
        row["thread_noise"] = f"{rows}/{ulp}" if rows is not None else None
        table.add_row(*(_fmt(row[k]) for _, k in columns))
    console.print(table)
    console.print(f"Records: [cyan]{ws.root / 'reference'}[/]")


@app.command("serve")
def serve_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    dataset: DatasetOpt = None,
    model: ModelOpt = None,
    image: Annotated[
        list[str] | None,
        typer.Option(
            help="upstream (KServe's image), rock (Canonical's, main) or rock-stable "
            "(Canonical's, as Charmed Kubeflow 1.11 deploys it); repeatable."
        ),
    ] = None,
    method: Annotated[
        list[str] | None,
        typer.Option(help="predict or proba (sklearnserver), native (xgb/lgb); default all."),
    ] = None,
    wire: Annotated[
        list[str] | None,
        typer.Option(help="v1, v2-fp64, v2-fp32, grpc-fp64 or grpc-fp32; repeatable."),
    ] = None,
    missing: Annotated[
        list[str] | None, typer.Option(help="How NaN is written in JSON: null or nan.")
    ] = None,
    batch_size: Annotated[
        list[int] | None, typer.Option("--batch-size", "-b", help="Rows per request.")
    ] = None,
    rows: Annotated[
        int | None,
        typer.Option(min=1, help="Replay only the first N golden rows (slow sweeps)."),
    ] = None,
    pull: Annotated[bool, typer.Option(help="Pull images that are not present.")] = True,
) -> None:
    """Replay golden sets through KServe model servers running as containers."""
    from parity.serving import container, harness
    from parity.serving.protocol import WIRES, RequestConfig
    from parity.serving.runtimes import IMAGE_SOURCES

    if not container.docker_available():
        raise typer.BadParameter("docker is not available")
    sources = image or ["upstream", "rock"]
    if bad := [s for s in sources if s not in IMAGE_SOURCES]:
        raise typer.BadParameter(f"unknown image source: {', '.join(bad)}")
    if bad := [m for m in method or [] if m not in ("predict", "proba", "native")]:
        raise typer.BadParameter(f"unknown method: {', '.join(bad)}")
    try:
        # dict.fromkeys keeps order and drops duplicates: gRPC sets missing to 'native' whatever
        # --missing says, so 'null' and 'nan' give the same gRPC run.
        configs = list(
            dict.fromkeys(
                RequestConfig.parse(w, m, b)
                for w in wire or list(WIRES)
                for m in missing or ["null"]
                for b in batch_size or [32]
            )
        )
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    ws = Workspace(workdir)
    records = [
        r
        for r in sorted(ws.read_index().values(), key=lambda r: r.key)
        if r.task == "tabular"
        and (not dataset or r.dataset in dataset)
        and (not model or r.model in model)
    ]
    if not records:
        raise typer.BadParameter("no tabular models match: run `parity corpus build` first")
    results = harness.run(
        ws,
        records,
        sources,  # pyright: ignore[reportArgumentType]
        method,  # pyright: ignore[reportArgumentType]
        configs,
        pull,
        console.print,
        rows,
    )
    failed = [r for r in results if "error" in r or r["replay"]["rows_ok"] < r["replay"]["rows"]]
    console.print(
        f"{len(results)} served runs, {len(failed)} with failures. "
        f"Records: [cyan]{ws.root / 'served'}[/]"
    )


@app.command("isvc")
def isvc_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    dataset: DatasetOpt = None,
    model: ModelOpt = None,
    namespace: Annotated[
        str, typer.Option("--namespace", "-n", help="A Kubeflow profile namespace.")
    ] = "kubeflow-user-example-com",
    variant: Annotated[
        list[str] | None,
        typer.Option(
            help="v1 (KServe's server), v2 (what KServe picks for V2), mlflow, hf (the text "
            "classifiers on huggingfaceserver)."
        ),
    ] = None,
    batch_size: Annotated[
        list[int] | None, typer.Option("--batch-size", "-b", help="Rows per request.")
    ] = None,
    rows: Annotated[
        int | None, typer.Option(min=1, help="Replay only the first N golden rows.")
    ] = None,
    workers: Annotated[int, typer.Option(min=1, help="InferenceServices at a time.")] = 4,
    keep: Annotated[
        bool, typer.Option(help="Leave the InferenceServices running afterwards.")
    ] = False,
) -> None:
    """Serve the corpus as InferenceServices on Charmed Kubeflow and replay the golden sets.

    Run where kubectl reaches the cluster and ClusterIPs are routable (the cluster's node)."""
    from parity.serving import isvc

    kinds = variant or list(isvc.VARIANTS)
    if bad := [k for k in kinds if k not in isvc.VARIANTS]:
        raise typer.BadParameter(f"unknown variant: {', '.join(bad)}")
    ws = Workspace(workdir)
    records = [
        r
        for r in sorted(ws.read_index().values(), key=lambda r: r.key)
        if (not dataset or r.dataset in dataset) and (not model or r.model in model)
    ]
    if not records:
        raise typer.BadParameter("no models match")
    results = isvc.run(
        ws,
        records,
        namespace,
        kinds,  # pyright: ignore[reportArgumentType]
        batch_size or [32],
        rows,
        workers,
        keep,
        console.print,
    )
    failed = [r for r in results if "error" in r or r["replay"]["rows_ok"] < r["replay"]["rows"]]
    console.print(f"{len(results)} served runs, {len(failed)} with failures.")


@app.command("compat")
def compat_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    timeout: Annotated[
        float, typer.Option(help="Seconds to wait for a server to load the model.")
    ] = 60,
) -> None:
    """Can each server load a model logged with MLflow's defaults? (needs credit-g built)"""
    from parity.serving import compat, container

    if not container.docker_available():
        raise typer.BadParameter("docker is not available")
    frame = compat.run(Workspace(workdir), log=console.print, timeout=timeout)
    table = Table(title="Compatibility probes")
    for col in ("probe", "server", "image", "outcome", "detail"):
        table.add_column(col)
    for _, r in frame.iterrows():
        table.add_row(
            str(r["probe"]), str(r["server"]), str(r["image"]), str(r["outcome"]), str(r["detail"])
        )
    console.print(table)


@app.command("compare")
def compare_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Where the CSVs and tables.md go.")
    ] = Path("results/serving"),
) -> None:
    """Compare every served run with the reference and write the tables."""
    import pandas as pd

    from parity import compare, tables

    ws = Workspace(workdir)
    cmp = compare.run(ws)
    if cmp.empty:
        raise typer.BadParameter("no served runs yet: run `parity serve` first")
    agree = compare.images_agree(ws)
    compat_path = ws.root / "compat" / "compatibility.csv"
    compat = pd.read_csv(compat_path) if compat_path.exists() else None
    sidecars = [sc for sc, _ in compare.served_runs(ws) if sc.get("isvc")]
    path = tables.write(ws, cmp, agree, compat, out, sidecars)

    table = Table(title="Served runs by tier")
    for col in ("tier", "factor", "runs", "bit-identical", "divergent", "rows refused"):
        table.add_column(col, justify="left" if col in ("tier", "factor") else "right")
    labelled = cmp.fillna({"config_factor": "-"})
    for tier, factor in sorted(set(zip(labelled["tier"], labelled["config_factor"], strict=True))):
        g = labelled.loc[(labelled["tier"] == tier) & (labelled["config_factor"] == factor)]
        # Score runs: every score bit-identical. Label runs: every label equals predict().
        same = g["rows_differing"].where(g["output_kind"] != "label", g["label_vs_predict_rows"])
        identical = int(((same == 0) & (g["rows_failed"] == 0)).sum())
        table.add_row(
            str(tier),
            str(factor),
            str(len(g)),
            str(identical),
            str(int(g["divergent"].sum())),
            f"{int(g['rows_failed'].sum()):,}",
        )
    console.print(table)
    console.print(f"Tables: [cyan]{path}[/]")


@app.command("triage")
def triage_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    path: Annotated[
        str, typer.Option("--path", "-p", help="Only served paths matching this glob.")
    ] = "*",
    dataset: DatasetOpt = None,
    model: ModelOpt = None,
    controls: Annotated[
        int, typer.Option(help="Also triage this many non-divergent runs, as controls.")
    ] = 0,
    where: Annotated[
        str, typer.Option(help="auto: docker if the image is local, else a pod; or docker, pod.")
    ] = "auto",
    namespace: Annotated[
        str, typer.Option("--namespace", "-n", help="Namespace for triage pods.")
    ] = "kubeflow-user-example-com",
    redo: Annotated[bool, typer.Option(help="Triage runs that already have a result.")] = False,
    text: Annotated[
        bool, typer.Option(help="Triage the text classifiers' runs instead of the tabular ones.")
    ] = False,
    cpu: Annotated[
        str,
        typer.Option(
            help="CPU limit of the image's container or pod. Libraries size their thread pools "
            "from the cores they see, not the limit, so this changes speed, not results."
        ),
    ] = CPU_LIMIT,
) -> None:
    """RQ2: walk every divergent run from the reference to the served answer, one stage at a
    time, inside the image it was served from, and name the stage that causes it."""
    from parity.triage import run as triage_run

    if where not in ("auto", "docker", "pod"):
        raise typer.BadParameter("--where must be auto, docker or pod")
    ws = Workspace(workdir)
    jobs = triage_run.select(ws, path, dataset, model, controls, text=text)
    n_div = sum(not j.control for j in jobs)
    console.print(f"{n_div} divergent runs and {len(jobs) - n_div} controls selected")

    def log(message: str) -> None:
        console.print(message, markup=False, highlight=False)

    where_: triage_run.Where = where  # pyright: ignore[reportAssignmentType]
    results = list(
        triage_run.run(ws, jobs, where_, namespace, skip_done=not redo, log=log, cpu=cpu)
    )
    console.print(f"{len(results)} runs triaged into {ws.root / 'triage'}")


@app.command("triage-report")
def triage_report_cmd(
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Where the CSVs and tables.md go.")
    ] = Path("results/rq2"),
) -> None:
    """Tabulate the walks `parity triage` stored: every divergence by cause, the controls, one
    walk per cause, and the text classifiers."""
    from parity.triage import report

    path = report.write(Workspace(workdir), out)
    console.print(f"Tables: [cyan]{path}[/]")


@app.command("repro")
def repro_cmd(
    path: Annotated[str, typer.Option("--path", "-p", help="The served path, in full.")],
    dataset: Annotated[str, typer.Option("--dataset", "-d", help="The dataset.")],
    model: Annotated[str, typer.Option("--model", "-m", help="The model.")],
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Where to write it (default: repro/...).")
    ] = None,
    row: Annotated[
        int | None, typer.Option(help="This row_id instead of the one the cause moves most.")
    ] = None,
    check: Annotated[
        bool, typer.Option(help="Start the server here and confirm the answer, bit for bit.")
    ] = False,
    pull: Annotated[bool, typer.Option(help="Pull the image if it is not local.")] = False,
) -> None:
    """The smallest reproduction of a triaged run: the model, one row, one request, and a
    script that starts the image the run was served from and sends it."""
    from parity.triage import repro

    target = out or Path("repro") / path / dataset / model
    try:
        result = repro.make(
            Workspace(workdir), path, dataset, model, target, row_id=row, check=check, pull=pull
        )
    except repro.ReproError as e:
        raise typer.BadParameter(str(e)) from e
    console.print(
        f"row {result['row_id']}: reference {result['reference']!r}, "
        f"served {result['served']!r} ({result['cause_text'] or result['cause']})"
    )
    if check:
        for kind, outcome in result["check"].items():
            verdict = "[green]reproduces[/]" if outcome["reproduces"] else "[red]differs[/]"
            got = outcome["error"] or repr(outcome["value"])
            console.print(f"  {kind.replace('_', ' ')}: {got}  {verdict}")
    console.print(f"Reproduction: [cyan]{target / 'repro.sh'}[/]")


@app.command("consequence")
def consequence_cmd(
    corpus_path: CorpusOpt = DEFAULT_CORPUS,
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    triage: Annotated[
        Path, typer.Option(help="RQ2's triage table, for the cause of each run.")
    ] = Path("results/rq2/triage.csv"),
    out: Annotated[Path, typer.Option(help="Where the tables go.")] = Path("results/rq3"),
) -> None:
    """RQ3: price every recorded run at the operating points (alerts, cost, cost-ratio sweep)."""
    import pandas as pd

    from parity import consequence

    ws = Workspace(workdir)
    ws.init()
    causes = pd.read_csv(triage) if triage.exists() else None
    frame = consequence.run(
        ws, load_corpus(corpus_path), triage=causes, progress=lambda k: console.print(k)
    )
    path = consequence.write(frame, out)
    console.print(f"Tables: [cyan]{path}[/]")


@app.command("faults")
def faults_cmd(
    corpus_path: CorpusOpt = DEFAULT_CORPUS,
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
    inject: Annotated[
        bool, typer.Option(help="Serve the injected faults (Docker); else reuse the last run.")
    ] = False,
    triage: Annotated[
        Path, typer.Option(help="RQ2's triage table, for the cause of each run.")
    ] = Path("results/rq2/triage.csv"),
    out: Annotated[Path, typer.Option(help="Where the tables go.")] = Path("results/rq4"),
) -> None:
    """RQ4: which checks catch which serving faults, and the golden set the gate needs."""
    import pandas as pd

    from parity import faults

    ws = Workspace(workdir)
    ws.init()
    recorded = faults.recorded(ws, pd.read_csv(triage) if triage.exists() else None)
    cached = ws.root / "faults" / "injected.parquet"
    if inject:
        injected = faults.injected(ws, load_corpus(corpus_path), log=console.print)
        cached.parent.mkdir(parents=True, exist_ok=True)
        injected.to_parquet(cached, index=False)
    elif cached.exists():
        injected = pd.read_parquet(cached)
    else:
        injected = pd.DataFrame()
    path = faults.write(pd.concat([recorded, injected], ignore_index=True), out)
    console.print(f"Tables: [cyan]{path}[/]")


def _thresholds(values: list[str] | None) -> dict[str, float]:
    """``NAME=VALUE`` or a bare ``VALUE`` (named t1, t2, ...); 0.5 when none is given."""
    if not values:
        return {"fixed": 0.5}
    out: dict[str, float] = {}
    for i, v in enumerate(values, 1):
        name, _, number = v.rpartition("=")
        try:
            out[name or f"t{i}"] = float(number)
        except ValueError:
            raise typer.BadParameter(f"{v!r}: expected NAME=VALUE, e.g. cost=0.21") from None
    return out


def _read_table(path: Path) -> Any:
    import pandas as pd

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise typer.BadParameter(f"{path}: expected a .parquet or .csv file")


@gate_app.command("bundle")
def gate_bundle_cmd(
    golden: Annotated[
        Path, typer.Argument(help="Golden rows: a .parquet or .csv of numeric features.")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="The bundle directory to write.")],
    model: Annotated[
        str | None,
        typer.Option(help="An MLflow model URI: score the rows with it, in process."),
    ] = None,
    scores: Annotated[
        str | None,
        typer.Option(help="Or: the column that already holds the validated scores."),
    ] = None,
    threshold: Annotated[
        list[str] | None,
        typer.Option(help="An operating point, NAME=VALUE (repeatable). Default: 0.5."),
    ] = None,
    label: Annotated[
        str | None, typer.Option(help="A 0/1 label column: adds alerts and cost to reports.")
    ] = None,
    row_id: Annotated[str | None, typer.Option("--id", help="A row-id column.")] = None,
    feature: Annotated[
        list[str] | None,
        typer.Option(help="The feature columns, in the model's order (default: all others)."),
    ] = None,
    cost_ratio: Annotated[
        float | None, typer.Option(help="Cost of a missed positive in false alarms (FP + r*FN).")
    ] = None,
    positive_index: Annotated[
        int, typer.Option(help="The positive class's column in predict_proba.")
    ] = 1,
    outputs: Annotated[
        int | None, typer.Option(help="Outputs per row a faithful answer has (for the schema).")
    ] = None,
    wire: Annotated[str, typer.Option(help="v2-fp64 (default) or v1.")] = "v2-fp64",
) -> None:
    """Write the bundle a gate needs: your golden rows, the scores your validated model gave
    them, and the thresholds you act on. Run it where the model was validated."""
    from parity import gate

    if (model is None) == (scores is None):
        raise typer.BadParameter("pass exactly one of --model and --scores")
    table = _read_table(golden)
    reserved = {c for c in (label, row_id, scores) if c}
    names = list(feature) if feature else [str(c) for c in table.columns if c not in reserved]
    n_outputs = outputs
    if model is not None:
        from parity import model_scores

        try:
            values = model_scores.predict(model_scores.load(model), table[names].astype("float64"))
        except (RuntimeError, ValueError) as e:
            console.print(f"[red]{e}[/]")
            raise typer.Exit(2) from None
        n_outputs = outputs or (values.shape[1] if values.ndim == 2 else 1)
        validated = gate.positive_scores(values, positive_index)
    else:
        assert scores is not None
        if scores not in table.columns:
            raise typer.BadParameter(f"no column {scores!r} in {golden}")
        validated = table[scores].to_numpy(dtype="float64")
    try:
        bundle = gate.bundle_from_table(
            table,
            validated,
            _thresholds(threshold),
            features=names,
            label=label,
            row_id=row_id,
            positive_index=positive_index,
            expected_outputs=n_outputs,
            cost_ratio=cost_ratio,
            wire=wire,
            meta={"source": str(golden), "model": model or f"scores column {scores!r}"},
        )
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(2) from None
    path = gate.write_bundle(bundle, out)
    points = ", ".join(f"{k} {v:g}" for k, v in bundle.thresholds.items())
    console.print(
        f"Bundle: [cyan]{path}[/] ({len(bundle.row_ids):,} rows, "
        f"{len(bundle.feature_names)} features; thresholds: {points})"
    )


@gate_app.command("corpus-bundle")
def gate_corpus_bundle_cmd(
    dataset: Annotated[str, typer.Option("--dataset", "-d", help="The dataset.")],
    model: Annotated[str, typer.Option("--model", "-m", help="The model.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="The bundle directory to write.")],
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
) -> None:
    """Write the bundle for one of the study's corpus models: its golden set, the validated
    scores and the frozen thresholds."""
    from parity import bundles, gate

    ws = Workspace(workdir)
    record = ws.read_index()[f"{dataset}/{model}"]
    path = gate.write_bundle(bundles.bundle_for(ws, record), out)
    console.print(f"Bundle: [cyan]{path}[/]")


@gate_app.command("check")
def gate_check_cmd(
    bundle: Annotated[Path, typer.Option("--bundle", "-b", help="A bundle directory.")],
    url: Annotated[str, typer.Option(help="The endpoint's base URL, e.g. http://host:8080.")],
    model_name: Annotated[str, typer.Option("--model-name", help="The served model's name.")],
    wire: Annotated[
        str | None, typer.Option(help="v1, v2-fp64 or v2-fp32 (default: the bundle's).")
    ] = None,
    batch_size: Annotated[int, typer.Option(help="Rows per request.")] = 32,
    header: Annotated[
        list[str] | None,
        typer.Option(help="A request header, Name=value (repeatable): a Host, a token."),
    ] = None,
    output: Annotated[
        list[str] | None,
        typer.Option(help="A V2 output to ask for (repeatable), e.g. predict_proba for MLServer."),
    ] = None,
    max_flips: Annotated[
        int, typer.Option(help="Decisions allowed to differ per operating point.")
    ] = 0,
    report: Annotated[Path | None, typer.Option(help="Write the report as JSON.")] = None,
    markdown: Annotated[Path | None, typer.Option(help="Write the report as Markdown.")] = None,
) -> None:
    """Replay a bundle's golden set through an endpoint and compare the decisions with the
    validated ones. Exits 1 if any decision differs (beyond --max-flips) or any row is refused."""
    import json

    from parity import gate

    headers = dict(h.split("=", 1) for h in header or [])
    result = gate.check(
        gate.load_bundle(bundle),
        url,
        model_name,
        wire=wire,
        batch_size=batch_size,
        headers=headers,
        outputs=tuple(output) if output else None,
        tolerance=gate.Tolerance(max_flips=max_flips),
    )
    text = result.to_markdown()
    console.print(text, markup=False, highlight=False)
    if report is not None:
        report.write_text(json.dumps(result.to_dict(), indent=2, default=str) + "\n")
    if markdown is not None:
        markdown.write_text(text)
    raise typer.Exit(0 if result.passed else 1)


@gate_app.command("image")
def gate_image_cmd(
    image: Annotated[str, typer.Argument(help="The model-server image to check.")],
    runtime_name: Annotated[
        str | None, typer.Option("--runtime", help="Its runtime (default: from the image name).")
    ] = None,
    dataset: Annotated[
        list[str] | None, typer.Option("--dataset", "-d", help="Only these datasets.")
    ] = None,
    model: Annotated[list[str] | None, typer.Option("--model", "-m", help="Only these.")] = None,
    wire: Annotated[str | None, typer.Option(help="v1 or v2-fp64 (default: v2-fp64).")] = None,
    pull: Annotated[bool, typer.Option(help="Pull the image first.")] = False,
    out: Annotated[
        Path | None, typer.Option(help="Write each model's report and a summary here.")
    ] = None,
    workdir: WorkdirOpt = DEFAULT_WORKDIR,
) -> None:
    """Serve every corpus model the image's runtime handles, as the charm runs it, and run the
    gate on each. Exits 1 unless every model makes every validated decision."""
    import json

    from parity import imagecheck

    ws = Workspace(workdir)
    ws.init()
    rt = imagecheck.runtime_for(image, runtime_name)
    keys = [
        r.key
        for r in imagecheck.models_for(ws, rt)
        if (not dataset or r.dataset in dataset) and (not model or r.model in model)
    ]
    checks = imagecheck.check_image(
        ws, image, runtime_name=rt.name, keys=keys, wire=wire, pull=pull, log=console.print
    )
    text = f"Image: `{image}`\n\n" + imagecheck.summary(checks)
    console.print(text, markup=False, highlight=False)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for c in checks:
            name = c.key.replace("/", "__") + ".json"
            (out / name).write_text(json.dumps(c.to_dict(), indent=2, default=str) + "\n")
        (out / "summary.md").write_text(text)
    raise typer.Exit(0 if checks and all(c.passed for c in checks) else 1)


if __name__ == "__main__":
    app()
