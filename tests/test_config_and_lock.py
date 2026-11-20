import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from parity import lock
from parity.cli import app
from parity.config import MODEL_KINDS, load_corpus

from .conftest import REPO


def test_shipped_corpus_is_valid() -> None:
    corpus = load_corpus(REPO / "corpus" / "corpus.yaml")
    assert len(corpus.datasets) >= 5
    assert set(corpus.models) == set(MODEL_KINDS)
    assert len(corpus.text) == 2
    fraud = corpus.dataset("creditcard-fraud")
    assert corpus.golden_rows_for(fraud) == "all"
    assert corpus.cost_ratio_for(corpus.dataset("credit-g")) == 5.0
    for t in corpus.text:
        assert len(t.model_revision) == 40
        assert len(t.dataset_revision) == 40


def test_shipped_lock_covers_the_corpus() -> None:
    lock_path = REPO / "corpus" / "corpus.lock.json"
    if not lock_path.exists():
        pytest.skip("no lock yet")
    locked = json.loads(lock_path.read_text())
    corpus = load_corpus(REPO / "corpus" / "corpus.yaml")
    assert set(locked.get("tabular", {})) == {d.name for d in corpus.datasets}


def test_lock_add_match_mismatch_update(tmp_path: Path) -> None:
    path = tmp_path / "lock.json"
    entry = {"rows": 10, "sha": "abc"}
    assert lock.check_and_update(path, "tabular", "a", entry, update=False) == "added"
    assert lock.check_and_update(path, "tabular", "a", entry, update=False) == "matched"
    changed = {"rows": 10, "sha": "abd"}
    with pytest.raises(lock.LockMismatchError, match="sha"):
        lock.check_and_update(path, "tabular", "a", changed, update=False)
    assert lock.check_and_update(path, "tabular", "a", changed, update=True) == "updated"
    assert json.loads(path.read_text())["tabular"]["a"] == changed


def test_cli_corpus_show() -> None:
    result = CliRunner().invoke(
        app, ["corpus", "show", "--corpus", str(REPO / "corpus" / "corpus.yaml")]
    )
    assert result.exit_code == 0, result.output
    assert "creditcard-fraud" in result.output
