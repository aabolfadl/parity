"""The table helpers: cells that summarise runs, and Markdown that GitHub renders."""

import pandas as pd

from parity import tables


def _runs(
    differing: list[float], divergent: list[bool], ok: list[int] | None = None
) -> pd.DataFrame:
    rows_ok = ok if ok is not None else [100] * len(differing)
    return pd.DataFrame({"rows_differing": differing, "divergent": divergent, "rows_ok": rows_ok})


def test_cell_counts_identical_jitter_and_divergent_runs() -> None:
    assert tables._cell(_runs([0] * 6, [False] * 6)) == "6/6 identical"
    assert tables._cell(_runs([0, 0, 0, 4, 2, 5], [False] * 6)) == "3 identical + 3 jitter"
    cell = tables._cell(_runs([0, 0, 0, 0, 0, 365], [False] * 5 + [True]))
    assert cell == "5 identical + **1 divergent**"
    assert tables._cell(_runs([], [])) == ""
    failed = _runs([0, float("nan")], [False, True], ok=[100, 0])
    assert tables._cell(failed) == "1 identical + **1 failed**"


def test_ulp_counts_switch_to_scientific_past_a_million() -> None:
    assert tables._ulp(3) == "3"
    assert tables._ulp(3315640372607133) == "3.3e+15"


def test_markdown_rows_match_the_header() -> None:
    frame = pd.DataFrame({"a": [1, None], "largest abs Δscore": ["1.3e-01", "0"]})
    lines = tables._md(frame).splitlines()
    assert lines[0] == "| a | largest abs Δscore |"
    assert all(line.count("|") == 3 for line in lines)
    assert lines[3] == "|  | 0 |"  # a missing value renders as an empty cell


def test_compat_summary_puts_both_images_on_one_row() -> None:
    compat = pd.DataFrame(
        {
            "probe": ["p", "p"],
            "logged with": ["defaults", "defaults"],
            "server": ["xgbserver", "xgbserver"],
            "image": ["upstream", "rock"],
            "files the server accepts": ["model.ubj, input_example.json"] * 2,
            "outcome": ["exited", "restart loop"],
            "detail": ["RuntimeError: x", "2026-12-01T10:22:10.032Z [xgbserver] RuntimeError: x"],
        }
    )
    row = tables.compat_summary(compat).iloc[0]
    assert (row["upstream"], row["rock"]) == ("exited", "restart loop")
    assert row["why"] == "RuntimeError: x"
