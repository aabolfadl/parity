"""Draw the paper's data figures into paper/figures/.

    uv run python paper/figures.py

Figure 1 reads one served run and its reference from artifacts/ (built by `parity corpus build`,
`parity reference` and `parity isvc`); figures 3 and 4 read only the committed results. Colours are
the first slots of a categorical palette checked for colour-vision deficiency; every series also
has its own marker or line style, so the figures survive greyscale printing.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from parity import consequence, faults

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, MUTED, GRID, DOTS = "#191919", "#666666", "#e3e3e3", "#c4c4c4"
COLUMN = 3.45  # inches: one IEEE column

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def scores(dataset: str, model: str, path: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Validated and served P(positive) for one run, joined on the golden row id."""
    art = ROOT / "artifacts"
    ref = pd.read_parquet(art / "reference" / dataset / f"{model}.parquet")
    record = json.loads((art / "reference" / dataset / f"{model}.json").read_text())["record"]
    served = pd.read_parquet(art / "served" / path / dataset / f"{model}.parquet")
    served = served.loc[served["ok"], ["row_id", "out_1"]].rename(columns={"out_1": "served"})
    frame = ref[["row_id", "score"]].merge(served, on="row_id", validate="one_to_one")
    return frame, record["thresholds"]


def figure_scatter() -> Path:
    """adult/lr served by MLServer 1.5.0: same decisions at 0.5, missed alerts below it."""
    frame, t = scores("adult", "lr", "isvc.mlserver.upstream.proba.v2-fp64.null.b32")
    x, y = frame["score"].to_numpy(), frame["served"].to_numpy()
    flipped = {name: (x >= t[name]) != (y >= t[name]) for name in ("fixed", "cost", "budget")}
    assert not flipped["fixed"].any()
    same = ~(flipped["cost"] | flipped["budget"])

    fig, ax = plt.subplots(figsize=(COLUMN, 2.55))
    ax.scatter(
        x[same],
        y[same],
        s=3,
        color=DOTS,
        linewidths=0,
        rasterized=True,
        label=f"same decisions ({same.sum():,})",
    )
    ax.scatter(
        x[flipped["cost"]],
        y[flipped["cost"]],
        s=5,
        color=BLUE,
        marker="o",
        linewidths=0,
        rasterized=True,
        label=f"alert lost at cost ({flipped['cost'].sum():,})",
    )
    ax.scatter(
        x[flipped["budget"]],
        y[flipped["budget"]],
        s=7,
        color=ORANGE,
        marker="^",
        linewidths=0,
        rasterized=True,
        label=f"alert lost at budget ({flipped['budget'].sum():,})",
    )
    for name, label in (
        ("cost", "cost threshold"),
        ("budget", "budget threshold"),
        ("fixed", "fixed threshold"),
    ):
        v = t[name]
        ax.axvline(v, color=MUTED, linewidth=0.6, zorder=0)
        ax.axhline(v, color=MUTED, linewidth=0.6, zorder=0)
        ax.annotate(
            f"{label} {v:.3g}",
            (0.99, v),
            xytext=(0, 1.5),
            textcoords="offset points",
            va="bottom",
            ha="right",
            fontsize=6.5,
            color=INK,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("validated score (in process, scikit-learn 1.5.2)")
    ax.set_ylabel("served score (MLServer 1.5.0)")
    legend = ax.legend(
        loc="upper left",
        handletextpad=0.2,
        borderaxespad=0.3,
        markerscale=2.2,
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        edgecolor="none",
    )
    legend.set_zorder(5)
    ax.set_aspect("equal")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "scatter.pdf"
    fig.savefig(path, dpi=400)
    plt.close(fig)
    return path


def figure_ratio() -> Path:
    """Decisions changed at the cost-optimal threshold as the cost ratio grows."""
    frame = consequence._with_derived(pd.read_csv(ROOT / "results/rq3/consequence.csv"))
    frame = frame.loc[(frame["rows"] > 0) & (frame["point"] == "cost")]
    series = [
        ("labels", "labels", BLUE, "o", "-"),
        ("mlserver", "MLServer 1.5.0", ORANGE, "^", "--"),
        ("v1-null", "V1 null", AQUA, "s", ":"),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.85))
    for key, label, colour, marker, style in series:
        g = frame.loc[frame["fault"] == key]
        by_r = g.groupby("cost_ratio")["changed"].sum().sort_index()
        ax.plot(
            by_r.index,
            by_r.to_numpy(),
            color=colour,
            marker=marker,
            linestyle=style,
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=label,
        )
        ax.annotate(
            f"{int(by_r.iloc[-1]):,}",
            (by_r.index[-1], by_r.iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=6.5,
            color=INK,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ratios = sorted(float(r) for r in frame["cost_ratio"].unique())
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.minorticks_off()
    ax.set_xlim(0.85, 32)
    ax.set_xlabel("cost ratio $r$ (a missed positive costs $r$ false alarms)")
    ax.set_ylabel("decisions changed")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        handlelength=2.4,
        columnspacing=1.0,
        borderaxespad=0.1,
    )
    path = OUT / "ratio.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def figure_detection() -> Path:
    """Mean probability that a uniform golden set of m rows holds a changed row."""
    frame = pd.read_csv(ROOT / "results/rq4/faults.csv")
    frame = frame[(frame["rows_changed"] > 0) & (frame["rows_failed"] == 0)]
    m = np.unique(np.round(np.logspace(1, np.log10(56_962), 60)).astype(int))
    series = [
        ("labels", "labels instead of scores", BLUE, "o", "-"),
        ("mlserver", "MLServer 1.5.0", ORANGE, "^", "--"),
        ("v1-null", "V1 null into an imputer", AQUA, "s", ":"),
        ("permuted", "two features swapped", YELLOW, "D", "-."),
        ("stale", "unvalidated retrain", MAGENTA, "v", (0, (5, 1.5, 1, 1.5, 1, 1.5))),
    ]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
    for key, label, colour, marker, style in series:
        g = frame[frame["fault"] == key]
        pairs = list(zip(g["rows"].astype(int), g["rows_changed"].astype(int), strict=True))
        mean = [np.mean([faults.detection(n, f, int(k)) for n, f in pairs]) for k in m]
        ax.plot(
            m,
            mean,
            color=colour,
            linestyle=style,
            marker=marker,
            markevery=8,
            markersize=3.5,
            markeredgecolor="white",
            markeredgewidth=0.5,
            label=f"{label} ({len(g)})",
        )
    ax.set_xscale("log")
    ax.set_xlim(10, 56_962)
    ax.set_ylim(0, 1.01)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("golden rows $m$ (uniform sample)")
    ax.set_ylabel("instances caught (mean)")
    ax.legend(loc="lower right", handlelength=2.6)
    path = OUT / "detection.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    for draw in (figure_scatter, figure_ratio, figure_detection):
        print(draw().relative_to(ROOT))
