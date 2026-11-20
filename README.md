# parity

[![CI](https://github.com/aabolfadl/parity/actions/workflows/ci.yaml/badge.svg)](https://github.com/aabolfadl/parity/actions/workflows/ci.yaml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Is the model you serve the model you validated?**

On Kubeflow, a model is validated in one place and served in another. Metrics are computed in a
notebook or pipeline step, with the model loaded in-process. KServe then serves the same MLflow
artifact through a model-server image over a wire protocol. Between the two sit library
versions, a different base image, JSON or binary encoding, float32 casts, batching and
tokenisers. Teams check that the server *responds*. parity checks that it makes the same
**decisions**.

parity replays a fixed validation set through every path a model can take to production on
[Charmed Kubeflow](https://charmed-kubeflow.io/):

- the in-process MLflow reference;
- upstream KServe runtimes and Canonical's rebuilt runtime rocks;
- the V1 and V2 protocols.

It reports where decisions differ, why, and what that would cost. It will ship the check as a
Kubeflow Pipelines gate that runs before a model is promoted.

> **Status: week 1 of 7.** The corpus and the reference path work. The serving paths, the
> comparator, the gate and the preprint (arXiv, 28 December 2026) are next. See the
> [roadmap](#roadmap).

## Quick start

```bash
uv sync                                    # Python 3.11, versions pinned to the KServe 0.17 runtimes
uv run parity corpus build -d credit-g     # fetch, train 5 models, choose thresholds, log to MLflow
uv run parity reference -d credit-g        # reload every artifact and record scores and decisions
```

`parity corpus build` with no `-d` builds all six tabular datasets (about 6 minutes on a
laptop CPU). Add `--text` (after `uv sync --extra text`) for the two transformer classifiers.
To browse the runs:
`uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db`.

## The corpus

Six tabular datasets drawn from the standard benchmarks (TabArena, Grinsztajn et al.) and the
reference fraud dataset. Each gets five model families with a KServe server: logistic
regression, random forest, HistGradientBoosting, XGBoost and LightGBM. There are also two
transformer classifiers for KServe's `huggingfaceserver`, which makes 32 models in total. Why
each one was chosen, its licence, and the hypotheses it exercises are in
[docs/corpus.md](docs/corpus.md). The definition is
[corpus/corpus.yaml](corpus/corpus.yaml), and
[corpus/corpus.lock.json](corpus/corpus.lock.json) pins the encoded data, splits and golden
rows by hash: a rebuild that doesn't reproduce them fails.

| Dataset | Rows | Positive rate | Why it is here |
|---|---|---|---|
| credit-g | 1,000 | 30.0% | published 5:1 cost matrix, categorical-heavy |
| bank-marketing | 45,211 | 11.7% | contact budget, mixed types |
| credit-default | 30,000 | 22.1% | integer features: the float32 control |
| give-me-some-credit | 150,000 | 6.7% | continuous ratios, NaN in 20% of rows |
| adult | 48,842 | 23.9% | the benchmark everyone knows, categorical NaN |
| creditcard-fraud | 284,807 | 0.17% | alert budgets, full-mantissa floats |
| sst2-distilbert | 872 | - | KServe's own huggingfaceserver example |
| mnli-deberta-xsmall | 1,000 | - | NLI cross-encoder, sentence pairs |

## The reference path

The "validated" world. Every model is logged to MLflow with its native flavor and a pinned
requirements file. It is then reloaded from MLflow in-process and scores its golden set the way
a notebook would. For each row, parity records:

- the score (P(positive), in the model's native dtype);
- the native `predict()` label;
- what `mlflow.pyfunc` returns;
- the decision at each frozen operating point: 0.5, cost-optimal, and alert budget.

It also reloads every artifact a second time and compares the scores bit for bit. That is the
noise floor: a serving path can't be expected to agree with a reference that disagrees with
itself.

The training environment is pinned to the exact library versions inside the KServe 0.17.0
runtimes that Charmed Kubeflow deploys (scikit-learn 1.5.2, XGBoost 2.1.4, LightGBM 4.6.0,
NumPy 2.2.4, torch 2.9.1, transformers 4.57.1) and to MLflow 3.15.1. With versions aligned,
what remains is the serving stack itself. Version skew becomes a controlled factor.

### Reference summary (week 1)

All 32 models reload from MLflow and score bit-identically on every reload, and the whole
corpus rebuilds bit-identically from a fresh download. The two transformer classifiers
match their published accuracy (SST-2: 0.911 on 872 sentences; MNLI: 0.888 on
1,000 pairs). Per-model numbers:
[results/reference/summary.csv](results/reference/summary.csv).

| Dataset | Golden rows | Test ROC-AUC (lr / rf / hgb / xgb / lgbm) | `predict()` ≠ validated decision at the cost threshold |
|---|---|---|---|
| credit-g | 200 | 0.783 / 0.782 / 0.793 / 0.774 / 0.776 | 48.0% / 54.0% / 56.5% / 28.5% / 65.5% |
| bank-marketing | 5,000 | 0.750 / 0.722 / 0.757 / 0.739 / 0.754 | 15.7% / 11.7% / 13.6% / 13.8% / 14.7% |
| credit-default | 5,000 | 0.727 / 0.765 / 0.783 / 0.764 / 0.779 | 25.7% / 36.0% / 30.1% / 36.8% / 26.8% |
| give-me-some-credit | 5,000 | 0.695 / 0.842 / 0.864 / 0.854 / 0.864 | 6.7% / 8.0% / 10.4% / 8.2% / 9.5% |
| adult | 5,000 | 0.906 / 0.907 / 0.928 / 0.924 / 0.928 | 25.4% / 23.7% / 22.7% / 22.7% / 24.1% |
| creditcard-fraud | 56,962 | 0.963 / 0.938 / 0.969 / 0.981 / 0.979 | 0.07% / 0.02% / 0.02% / 0.01% / 0.01% |

Two things the reference path already shows, before any model server is involved:

- **Method semantics is a large gap.** KServe's sklearnserver returns `predict()` unless
  `PREDICT_PROBA=true` is set. `predict()` is a hard label at an implicit 0.5. A team that
  validated at its cost-optimal threshold would see 7-37% of decisions change on the four
  mid-prevalence datasets, and 29-66% on credit-g, whose published costs push the threshold
  far below 0.5. On the fraud dataset, where almost every score sits near zero, far from both
  thresholds, it is at most 0.07%.
- **A random forest does not reproduce its own scores.** scikit-learn adds per-tree
  probabilities across threads in a non-deterministic order. With the pickled `n_jobs=8`, up
  to 9 of 5,000 rows move by 1-2 ULP between identical calls (no decision flipped). The
  reference therefore scores forests single-threaded, and the jitter is kept as the noise
  floor for comparing served scores (sklearnserver will run with the pickled `n_jobs`).

## Roadmap

| Week | Work |
|---|---|
| W1 (16-22 Nov) | Corpus, repository, reference path. **Done** |
| W2 (23-29 Nov) | Container harness: upstream `sklearnserver` / `xgbserver` / `lgbserver` vs the reference over V1 and V2 REST; Canonical's rocks; first comparison tables |
| W3 (30 Nov-6 Dec) | `InferenceService` path on Charmed Kubeflow; MLServer, `huggingfaceserver`, gRPC, batch sizes; the full RQ1 matrix |
| W4 (7-13 Dec) | RQ2: ablate every divergence to a root cause; issues upstream |
| W5 (14-20 Dec) | RQ3: decision flips and cost at operating points; RQ4: the KFP fidelity gate and fault injection |
| W6-W7 | Paper, v0.1 release, arXiv on 28 December |

## Development

```bash
uv sync                    # add --extra text for the transformer models
uv run pytest              # includes a lossless round-trip test for every model family
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

## Licence

Apache-2.0. Datasets and models are fetched from OpenML and Hugging Face under their own
licences (listed in [docs/corpus.md](docs/corpus.md)); this repository redistributes no rows.
