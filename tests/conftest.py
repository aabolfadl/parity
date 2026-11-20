from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from parity.config import Corpus, Splits, TabularDataset

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def spec() -> TabularDataset:
    return TabularDataset(
        name="toy",
        openml_id=0,
        target="outcome",
        positive="yes",
        licence="test",
        source="synthetic",
        why="unit tests",
    )


@pytest.fixture
def corpus(spec: TabularDataset) -> Corpus:
    return Corpus(
        version=1,
        seed=123,
        splits=Splits(train=0.6, calibration=0.2, test=0.2),
        golden_rows=50,
        cost_ratio=5.0,
        models=["lr", "rf", "hgb", "xgb", "lgbm"],
        datasets=[spec],
    )


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """A small mixed-type frame: numeric with NaN, categorical with NaN, an object column."""
    rng = np.random.default_rng(42)
    n = 400
    x1 = rng.normal(size=n)
    x2 = rng.exponential(size=n)
    colour = rng.choice(["red", "green", "blue"], size=n)
    size = rng.choice(["S", "M", "L", "XL"], size=n)
    logit = 1.5 * x1 - 0.8 * x2 + (colour == "red") * 1.0
    outcome = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "yes", "no")
    x2[rng.random(n) < 0.1] = np.nan
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "count": rng.integers(0, 20, size=n),
            "colour": pd.Categorical(colour),
            "size": pd.Series(size, dtype=object),
            "outcome": outcome,
        }
    )
    frame.loc[rng.random(n) < 0.05, "colour"] = np.nan
    return frame
