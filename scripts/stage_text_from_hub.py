"""Rebuild the staged text models from the Hugging Face hub, byte for byte.

The text classifiers' staged directories (artifacts/staged/<task>/<model>/hf/, see
serving/staging.py) are what parity's build logged with mlflow.transformers. On a machine that
has the corpus but not the MLflow artifacts (the cluster's node, where copying ~520 MB of weights
is the slow part), this script loads each model and tokenizer at the corpus's pinned revision and
saves them the same way. With the locked transformers, torch and MLflow versions the result is
byte-identical: on 3 December 2026 all 11 files' SHA-256 matched the laptop's staged copies. It
prints every file's SHA-256 so that can be checked again.

    uv run --extra text python scripts/stage_text_from_hub.py [workdir]
"""

import hashlib
import logging
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow.transformers as mlflow_transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from parity.config import load_corpus

logging.getLogger("mlflow").setLevel(logging.ERROR)
root = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts")
corpus = load_corpus(Path(__file__).resolve().parents[1] / "corpus" / "corpus.yaml")
for task in corpus.text:
    tokenizer = AutoTokenizer.from_pretrained(task.model, revision=task.model_revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        task.model, revision=task.model_revision
    )
    tmp = Path(tempfile.mkdtemp()) / "model"
    # As text.build_one logs it; explicit requirements keep MLflow from probing for packages.
    mlflow_transformers.save_model(
        transformers_model={"model": model, "tokenizer": tokenizer},
        path=str(tmp),
        task="text-classification",
        pip_requirements=["torch", "transformers"],
    )
    out = root / "staged" / task.name / task.model.split("/")[-1] / "hf"
    out.mkdir(parents=True, exist_ok=True)
    for part in (tmp / "model", tmp / "components" / "tokenizer"):
        for f in part.iterdir():
            if f.is_file():
                shutil.copy2(f, out / f.name)
    for f in sorted(out.iterdir()):
        print(hashlib.sha256(f.read_bytes()).hexdigest(), f"{task.name}/{f.name}")
