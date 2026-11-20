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
from parity.workspace import Workspace

app = typer.Typer(
    no_args_is_help=True,
    help="Decision-level differential testing of model serving.",
    pretty_exceptions_show_locals=False,
)
corpus_app = typer.Typer(no_args_is_help=True, help="Inspect and build the corpus.")
app.add_typer(corpus_app, name="corpus")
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
        int, typer.Option(min=1, help="Reloads compared bit for bit (noise floor).")
    ] = 2,
) -> None:
    """Reload every logged model from MLflow and record its scores and decisions."""
    from parity import reference

    ws = Workspace(workdir)
    results = reference.run(ws, dataset, model, repeat, console.print)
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


if __name__ == "__main__":
    app()
