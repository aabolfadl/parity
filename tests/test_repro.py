import numpy as np
import pandas as pd
import pytest

from parity.thresholds import POLICIES
from parity.triage.repro import ReproError, _pinned, pick_row

THRESHOLDS: dict[str, float] = dict.fromkeys(POLICIES, 0.5)


def _walk(reference: list[float], served: list[float], **steps: list[float]) -> pd.DataFrame:
    frame = {"row_id": np.arange(len(reference)) + 100, "reference": reference}
    frame.update(steps)
    frame["deployment"] = served
    return pd.DataFrame(frame)


def test_a_row_whose_decision_flips_beats_a_larger_move() -> None:
    ref = [0.10, 0.49, 0.90]
    served = [0.30, 0.51, 0.90]  # row 0 moves more, row 1 crosses 0.5
    walk = _walk(ref, served, transport=served)
    assert pick_row(walk, "transport", label=False, thresholds=THRESHOLDS) == 1


def test_a_row_the_cause_moves_beats_one_an_earlier_step_moved() -> None:
    ref = [0.1, 0.1, 0.1]
    batch = [0.2, 0.1, 0.1]  # row 0 moved by the batch step, before the cause
    served = [0.2, 0.15, 0.1]
    walk = _walk(ref, served, batch=batch, transport=served)
    assert pick_row(walk, "transport", label=False, thresholds=THRESHOLDS) == 1


def test_a_failed_row_with_its_own_missing_value_is_picked() -> None:
    nan = float("nan")
    walk = _walk([0.2, 0.3, 0.4], [nan, nan, 0.4])  # rows 0 and 1 were in a refused body
    missing = np.array([False, True, False])
    assert pick_row(walk, None, label=False, thresholds=THRESHOLDS, missing=missing) == 1


def test_a_run_with_nothing_changed_has_nothing_to_reproduce() -> None:
    walk = _walk([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ReproError):
        pick_row(walk, None, label=True, thresholds=THRESHOLDS)


def test_the_script_pulls_the_digest_the_run_used() -> None:
    digest = "sha256:" + "a" * 64
    assert _pinned({"ref": "docker.io/kserve/sklearnserver:v0.17.0", "digest": digest}) == (
        f"docker.io/kserve/sklearnserver@{digest}"
    )
    assert _pinned({"ref": f"index.docker.io/charmedkubeflow/x@{digest}"}) == (
        f"docker.io/charmedkubeflow/x@{digest}"
    )
    assert _pinned({"ref": "localhost:5000/x", "digest": digest}) == f"localhost:5000/x@{digest}"
