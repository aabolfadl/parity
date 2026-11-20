"""Operating points: the thresholds at which a score becomes a decision.

Every policy flags a row when ``score >= threshold``. Thresholds are chosen on the calibration
split from reference scores and then frozen; serving paths are judged against the same
numbers, so any decision difference is caused by the score, never by the threshold.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

POLICIES = ("fixed", "cost", "budget")


class Thresholds(BaseModel):
    fixed: float
    cost: float
    budget: float
    cost_ratio: float
    alert_rate: float

    def as_dict(self) -> dict[str, float]:
        return {p: getattr(self, p) for p in POLICIES}


def cost_optimal(
    scores: NDArray[np.floating[Any]], y: NDArray[np.integer[Any]], ratio: float
) -> float:
    """The observed score that minimises c_FP*FP + c_FN*FN, with c_FP = 1 and c_FN = ratio.

    Candidates are the distinct calibration scores (flag everything at or above), plus +inf
    (flag nothing). Ties in cost go to the higher threshold, which raises fewer alerts.
    """
    s = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(y).astype(bool)
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    pos_sorted = labels[order]
    tp = np.cumsum(pos_sorted)
    fp = np.cumsum(~pos_sorted)
    # Only cut after the last row of each group of equal scores.
    last_of_group = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp, fp, cut = tp[last_of_group], fp[last_of_group], s_sorted[last_of_group]
    n_pos = int(labels.sum())
    cost = fp + ratio * (n_pos - tp)
    candidates = np.r_[cost, ratio * n_pos]
    thresholds = np.r_[cut, math.inf]
    best = np.flatnonzero(candidates == candidates.min())
    return float(thresholds[best].max())


def budget(scores: NDArray[np.floating[Any]], alert_rate: float) -> float:
    """The k-th highest calibration score, k = ceil(alert_rate * n): a top-k alert budget."""
    s = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    k = max(1, math.ceil(alert_rate * len(s)))
    return float(s[k - 1])


def choose(
    scores: NDArray[np.floating[Any]],
    y: NDArray[np.integer[Any]],
    cost_ratio: float,
    alert_rate: float,
) -> Thresholds:
    return Thresholds(
        fixed=0.5,
        cost=cost_optimal(scores, y, cost_ratio),
        budget=budget(scores, alert_rate),
        cost_ratio=cost_ratio,
        alert_rate=alert_rate,
    )


def decide(scores: NDArray[np.floating[Any]], threshold: float) -> NDArray[np.bool_]:
    return np.asarray(scores, dtype=np.float64) >= threshold
