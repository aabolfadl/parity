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

It reports where decisions differ, why, and what that would cost. It ships the check as a
**fidelity gate**: a command, a Python API and Kubeflow Pipelines components that stop a model's
promotion when the deployed model would decide differently from the one that was validated.

> **Status: week 5 of 7.** The full RQ1 matrix (1,150 served runs, 12.9 million replayed
> predictions) and RQ2's root causes are done. Week 5 priced every divergence at the operating
> points ([RQ3](results/rq3/tables.md)), scored the gate against the checks teams run on 1,096
> serving faults ([RQ4](results/rq4/tables.md)), ran the gate in a pipeline on Charmed Kubeflow
> 1.11 ([three deployments, two blocked](results/rq4/ckf-gated-deploy.md)), and checked the
> whole corpus on KServe v0.22.0-rc1 before Charmed Kubeflow moves to it
> ([all 30 models pass](results/upgrade/README.md)). Next: the preprint (arXiv, 28 December
> 2026) and v0.1. See the [roadmap](#roadmap).

## The gate

A validation step that has chosen its thresholds writes a **bundle**: its golden rows, the
validated scores and the frozen operating points. A gate replays the bundle through the deployed
endpoint and compares *decisions*, at every operating point, row by row. It needs neither the
model nor its libraries.

```bash
pip install "serving-parity @ https://github.com/aabolfadl/parity/archive/main.tar.gz"   # PyPI with v0.1
```

```python
from parity import gate

bundle = gate.Bundle(row_ids=ids, X=X_golden, reference=scores, feature_names=columns,
                     thresholds={"fixed": 0.5, "cost": 0.149, "budget": 0.408},
                     labels=y_golden, cost_ratio=5.0, expected_outputs=2)
gate.write_bundle(bundle, "bundle/")   # or gate.log_bundle(bundle): MLflow, under fidelity/
```

```bash
parity gate check --bundle bundle/ --url http://adult-lr.example --model-name adult-lr
# exits 1 if any golden row would not get the validated decision; --output predict_proba for MLServer
```

What it prints for the same Adult model deployed with the runtime's defaults on Charmed Kubeflow
(labels: every decision at 0.5 is right, and a quarter of the rows at the cost threshold are not):

```
Fidelity gate: **FAIL**. 5,000 golden rows, 5,000 answered, 0 refused; 1,233 would not get the validated decision.

| operating point | threshold | decisions flipped | alerts (validated → served) | alert churn | cost, FP + r·FN (validated → served) |
|---|---|---|---|---|---|
| fixed | 0.5 | 0 | 951 → 951 | 0.0% | 2,725 → 2,725 (r = 5) |
| cost | 0.14947 | 1,233 | 2,184 → 951 | 56.5% | 1,558 → 2,725 (r = 5) |
| budget | 0.408218 | 222 | 1,173 → 951 | 18.9% | 2,341 → 2,725 (r = 5) |
```

**In a pipeline.** [`pipelines/fidelity_gate.yaml`](pipelines/fidelity_gate.yaml) and
[`pipelines/require_fidelity.yaml`](pipelines/require_fidelity.yaml) are KFP v2 components
(load them with `kfp.components.load_component_from_url`). The gate step always succeeds and
returns `passed` with a Markdown report and metrics, because KFP keeps no artifacts from a failed
step; `require_fidelity` then fails the run. [`pipelines/gated_deploy.yaml`](pipelines/gated_deploy.yaml)
is a complete example for Charmed Kubeflow: train, validate, log model and bundle to MLflow,
deploy an InferenceService, gate it, and set an MLflow alias only if it passed
([source](pipelines/pipeline.py), [the runs](results/rq4/ckf-gated-deploy.md)).

**Before a new server image ships.** `parity gate image <image>` serves every corpus model the
image's runtime handles, the way the charm's ServingRuntime runs the pod, and gates each one: a
check a rock's CI can run on every build.

```bash
parity gate image docker.io/kserve/sklearnserver:v0.22.0-rc1   # 18 of 18 models pass
```

## Quick start (the study)

```bash
uv sync                                    # Python 3.11, versions pinned to the KServe 0.17 runtimes
uv run parity corpus build -d credit-g     # fetch, train 5 models, choose thresholds, log to MLflow
uv run parity reference -d credit-g        # reload every artifact and record scores and decisions
uv run parity serve -d credit-g            # replay through KServe's servers in Docker (upstream + rock)
uv run parity compare                      # compare every served run with the reference; write tables
uv run parity triage                       # walk every divergent run to its cause, inside its image
uv run parity repro -p <path> -d credit-g -m lr --check   # one row, one request, one script
uv run parity consequence                  # RQ3: alerts, churn and cost at every operating point
uv run parity faults --inject              # RQ4: the gate and the usual checks on serving faults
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
  to 14 of 5,000 rows move by 1-3 ULP across 50 identical calls (no decision flipped). The
  reference therefore scores forests single-threaded, and the jitter measured over those 50
  calls is the noise floor for served scores (sklearnserver runs the forest with the pickled
  `n_jobs`).

## The serving paths

parity serves every model two ways and replays every golden set through each:

- **Containers** (`parity serve`): each KServe model server run the way the `kserve-controller`
  charm's ServingRuntime runs the pod (the same image and arguments, including `--nthread=1`,
  1 CPU, 2 GiB, a non-root user, the model at `/mnt/models` exactly as MLflow logged it), over V1,
  V2 and gRPC. Each server in three builds: KServe's upstream image, Canonical's rock on
  kserve-operators main, and the rock Charmed Kubeflow 1.11 actually deploys.
- **InferenceServices on Charmed Kubeflow 1.11** (`parity isvc`, run on the cluster's node): the
  model uploaded to the profile's MinIO and declared the way the CKF UATs declare it, with no
  runtime named, so KServe chooses as it does for a user. Each tabular model is declared three
  ways (default protocol, `protocolVersion: v2`, `modelFormat: mlflow`), and the two text
  classifiers go to huggingfaceserver. Requests enter at Knative's local gateway.

Every result records the image digest that answered and how it was started. The method and its definitions are in
[docs/design.md](docs/design.md), and every table is in
[results/serving/tables.md](results/serving/tables.md).

Divergences are counted in two tiers. **Implementation**: a faithful request (scores, float64
inputs, `null` for a missing value) gets a different answer. This is RQ1's headline.
**Configuration**: the server's default output method, a client that declares FP32, or a missing
value written as a bare `NaN` token.

### The full RQ1 matrix (week 3)

| Served by | lr | rf | hgb | xgb | lgbm |
|---|---|---|---|---|---|
| Containers, every build (upstream, main's rock, CKF 1.11's rock), V1/V2/gRPC | identical, except the V1 `null` case below | within its own thread jitter | identical | identical | identical |
| InferenceService, default protocol (CKF 1.11's rocks) | identical, except the V1 `null` case | within jitter | identical | identical | identical |
| InferenceService, `protocolVersion: v2` (**MLServer 1.5.0**) | **probabilities wrong on every row, 6/6 datasets** | within jitter | **fails to load, 6/6** | identical | identical |

- **Declaring `protocolVersion: v2` changes the server, and with it the libraries.** KServe picks
  MLServer 1.5.0 for scikit-learn, XGBoost and LightGBM models on V2 (its priority beats the
  KServe servers'), and that image is upstream `seldonio/mlserver:1.5.0` with scikit-learn 1.4.1
  and NumPy 1.26, while the models (and CKF's own sklearnserver rock) use scikit-learn 1.5.2.
  Logistic-regression probabilities come back as `sigmoid(2d)` instead of `sigmoid(d)`:
  scikit-learn 1.5 pickles `multi_class='deprecated'`, which 1.4.1 doesn't know, so it takes its
  multinomial branch. The served scores equal `sigmoid(2d)` to 3e-16. Labels and decisions at 0.5
  keep their sign, so a smoke test passes; at the cost-optimal and alert-budget thresholds 3,860
  decisions flip across the six datasets. HistGradientBoosting can't be unpickled by 1.4.1 at all.
- **The V1 `null` divergence happens end to end on Charmed Kubeflow too**: the same 365 adult rows
  move through an InferenceService with CKF 1.11's rock.
- **gRPC is bit-identical** in containers, but Charmed Kubeflow (like upstream KServe) offers no
  ClusterServingRuntime that lists `grpc-v2` for these formats, so an InferenceService can't ask
  for it.
- **Batch size 1 moves logistic-regression scores** (up to 37 ULP on dense inputs, no decision
  flipped; adult's four flips at batch 1 are the V1 `null` case again). scikit-learn does the same in process: the BLAS kernel for a one-row matrix sums in a
  different order. The served batch-1 scores equal the in-process ones bit for bit.
- **Text classifiers: no label flips** at batch sizes 1, 8 and 32. huggingfaceserver rounds
  probabilities to four decimals, and its logits differ from the reference by up to 1.5e-5, even at
  batch 1 (its rock runs torch 2.10.0; the reference 2.9.1). It takes no sentence pairs: a V1 pair
  is refused, and a V2 `[n, 2]` tensor is silently answered as 2n single sentences, so MNLI travels
  as `premise [SEP] hypothesis`.

To reproduce the cluster part (on the cluster's node, with `kubectl` and a Kubeflow profile):

```bash
uv run --extra cluster parity isvc -n <profile>                          # tabular, three declarations
uv run --extra cluster parity isvc -n <profile> --variant hf -b 1 -b 8 -b 32   # text
```

### First results (week 2)

| Tier | Runs | Bit-identical on every row | Within forest jitter | Divergent |
|---|---|---|---|---|
| Implementation | 120 | 106 | 12 | **2** |
| Configuration | 232 | 176 | 8 | 48 |

- **Canonical's rocks agree with the upstream images bit for bit.** Across 1.93 million served
  rows, the only differences are 100 random-forest rows inside the forest's own thread jitter.
  The builds differ in base OS (Ubuntu 22.04 vs Debian 12) and Python (3.11.0rc1 vs 3.11.15),
  but not in their numerical libraries.
- **One divergence, on both builds: V1, JSON `null`, and an imputer.** KServe builds V1 input
  with `np.array(instances)`, and one `null` in a batch makes that an object array of `None`.
  scikit-learn's `SimpleImputer(missing_values=np.nan)` doesn't treat `None` as missing, so a
  missing category reaches the one-hot encoder as an unseen one. For adult's logistic
  regression, 365 of 5,000 scores move by up to 0.13 and 10-11 decisions flip at each operating
  point. These are exactly the rows with a missing categorical value, and scoring the same
  object array in process reproduces the served scores bit for bit. V2 FP64 is unaffected.
- **The default output method is the largest gap.** sklearnserver returns `predict()` unless
  `PREDICT_PROBA=true` is set, and the charm doesn't set it. The served labels agree with the
  model's own `predict()`, but not with the decision validated at the cost-optimal threshold: on
  0-56.5% of rows, depending on the dataset. At 0.5 they differ only where a forest's score is
  exactly 0.5, because `predict()` breaks the tie towards the negative class.
- **FP32 inputs move scores but flipped no decision here.** Every logistic-regression score moves,
  by at most 4.1e-7, and 4 creditcard-fraud HistGradientBoosting rows move by 2.7e-5. XGBoost,
  LightGBM and the forests are unaffected.
- **A missing value written as `NaN`** is refused by V1 (HTTP 400 for every batch that contains
  one) and scored identically by V2.
- **Artifacts as MLflow 3.15 logs them by default** can't always be served
  ([table 7](results/serving/tables.md#7-compatibility-artifacts-as-mlflow-logs-them-by-default)).
  scikit-learn and LightGBM models are saved as `model.skops`, which sklearnserver and lgbserver
  start without. An XGBoost model logged with an `input_example` crashes xgbserver.
- **Two operability findings, not fidelity ones.** lgbserver's `--nthread=1` never reaches
  LightGBM, so under the 1-CPU limit a 32-row request takes ~100 ms instead of ~2 ms
  ([canonical/kserve-operators#869](https://github.com/canonical/kserve-operators/issues/869)).
  And a rock's container log contains none of the model server's own output, only Pebble's
  ([canonical/kserve-rocks#366](https://github.com/canonical/kserve-rocks/issues/366)).

To reproduce (about 70 minutes on a laptop, all images pulled):

```bash
uv run parity serve                    # every build, V1/V2/gRPC, FP64/FP32, batch 32
uv run parity serve -d adult -d give-me-some-credit --missing nan --wire v1 --wire v2-fp64
uv run parity serve --image upstream --method proba --method native \
  --wire v1 --wire v2-fp64 --wire grpc-fp64 -b 1 --rows 1000
uv run parity compat
uv run parity compare                  # writes results/serving/
```

## Root causes (RQ2, week 4)

`parity triage` takes each divergent run and recomputes its answer at every stage between the
validated model and the response, changing one thing per step: the machine, the model file the
runtime loads, the batch size, the thread settings, the rows the server's own decoder builds from
the request bodies as sent, the image's libraries, the runtime's own model class called in
process, and finally what was served. The steps that need the serving image run inside it, by
digest: `docker run` on a laptop, a pod on the cluster for an InferenceService. The first step
that fails, else the first that flips a decision, is the cause
([design §6](docs/design.md#6-root-causes-rq2)). Faithful runs are walked the same way as
controls.

`parity repro` then turns any triaged run into the smallest reproduction: the model, the one row
the divergence moves most, encoded exactly as the run sent it, and a script that starts the same
image by digest and sends it. `--check` confirms the answer bit for bit.

| Cause (the first step that changes the answer) | Runs | Decisions flipped | Where it goes |
|---|---|---|---|
| Transport: an FP32 tensor rounds every feature | 50 | 0 | not a bug: the client asked for FP32 |
| Transport: MLServer's MLflow runtime refuses FP32 for a float64 signature (HTTP 500) | 30 | every row fails | not a bug, if an unhelpful 500 |
| Environment: MLServer 1.5.0 can't load HistGradientBoosting (`_RemainderColsList` on 4 datasets, NumPy's `PCG64` on 2) | 30 | every row fails | [#879](https://github.com/canonical/kserve-operators/issues/879) and its [correction](https://github.com/canonical/kserve-operators/issues/879#issuecomment-7678102403) |
| Transport: V1 refuses a body holding a `NaN` token (every body, or some) | 32 | those rows fail | not a bug: JSON has no NaN |
| Batch size 1: OpenBLAS picks another kernel for a one-row matrix | 17 | 0 | not a bug: in process too |
| Environment: MLServer 1.5.0's scikit-learn 1.4.1 scores logistic regression as `sigmoid(2d)` | 12 | 7,720 | [#879](https://github.com/canonical/kserve-operators/issues/879) |
| Transport: V1 `null` becomes `None`, which an imputer doesn't treat as missing | 9 | 172 | [kserve/kserve#6874](https://github.com/kserve/kserve/issues/6874), [kserve-rocks#369](https://github.com/canonical/kserve-rocks/issues/369) |
| None: a forest's own thread jitter | 1 | 0 | noise |
| Text: the node's CPU, torch 2.10 vs 2.9.1, padding (up to 1.3e-5 in logits) | 6 | 0 labels | not a bug |

181 tabular runs and 6 text runs, plus 40 faithful runs walked as controls (none shows a cause).
The decisions flipped by MLServer are counted over both V2 datatypes (3,860 per datatype, as in
RQ1).

Every divergence is explained in process: the runtime's model class, called inside the image on
the same request bodies, returns what was served, so HTTP, the pod, Knative and Istio add nothing.

**Real divergences, and where they go.**

- *MLServer 1.5.0's scikit-learn 1.4.1* (logistic regression as `sigmoid(2d)`; HistGradientBoosting
  can't be loaded): filed as
  [canonical/kserve-operators#879](https://github.com/canonical/kserve-operators/issues/879) in
  week 3. The walk confirms it is the image's environment and nothing else, and found a second
  reason HistGradientBoosting can't load (NumPy 1.26 can't read NumPy 2's `Generator`), added as a
  [comment](https://github.com/canonical/kserve-operators/issues/879#issuecomment-7678102403).
- *V1 `null` is never imputed* (KServe's `get_predict_input` keeps `None`): an upstream KServe
  issue with a one-line fix tested in both images
  ([kserve/kserve#6874](https://github.com/kserve/kserve/issues/6874)), and a short kserve-rocks issue linking it
  ([canonical/kserve-rocks#369](https://github.com/canonical/kserve-rocks/issues/369)).
- *huggingfaceserver can't serve sentence pairs*, found while building the text paths: an
  upstream issue with a tested fix ([kserve/kserve#6875](https://github.com/kserve/kserve/issues/6875)), and a short kserve-rocks issue
  ([canonical/kserve-rocks#370](https://github.com/canonical/kserve-rocks/issues/370)).

The serving-fidelity UAT that would have caught
[kserve-operators#879](https://github.com/canonical/kserve-operators/issues/879) before a user did is proposed in
[canonical/charmed-kubeflow-uats#349](https://github.com/canonical/charmed-kubeflow-uats/issues/349):
a notebook that serves three small models on every runtime KServe picks and compares the scores,
not only the labels. On CKF 1.11 it passes for KServe's runtimes and fails, as it should, on
`protocolVersion: v2`.

**Not bugs (the equivalence note).** An FP32 tensor rounds every feature: the client asked for
it, and no decision flipped. Batch size 1 moves logistic-regression scores by up to 37 ULP because
OpenBLAS picks another kernel for a one-row matrix, in process as well. A V1 body holding a `NaN`
token is refused, since JSON has no NaN; that is why V1 clients send `null`, which leads to the
issue above. MLServer's MLflow runtime refuses FP32 for a float64 signature with HTTP 500: correct,
if unhelpful. A forest's 1-2 ULP are its own thread jitter. The text classifiers' logits move by up to 1.3e-5, with no label flipped and at most 4 of
1,000 MNLI probabilities changed in the fourth decimal: the node's CPU, torch 2.10 in the rock
against 2.9.1, and padding in a batch contribute about equally, and huggingfaceserver itself adds
nothing.

To reproduce:

```bash
uv run parity triage                    # containers on the laptop: docker run in each image
uv run parity triage --where pod -n <profile>     # InferenceServices: a pod on the cluster per image
uv run --extra text parity triage --text --where pod -n <profile> --cpu 4
uv run parity triage-report             # writes results/rq2/
```

## Consequence (RQ3, week 5)

Every recorded tabular run (1,132), judged by the gate itself at the operating points frozen on
the calibration split: alerts added and lost, alert churn, and the cost FP + 5·FN on the golden
labels. Then the cost-optimal threshold is chosen again for cost ratios 1, 2, 5, 10 and 20, and
every run judged at each ([tables](results/rq3/tables.md), `parity consequence`).

- **The threshold a team runs at decides what a fault costs.** Labels instead of scores change
  1,892 decisions at 0.5 (1,852 of them a forest's exact 0.5, which `predict()` sends to class 0;
  40 from V1 null in the same runs) and 263,214 at the cost-optimal threshold;
  MLServer's logistic regression changes none at 0.5 and 5,178 at the cost threshold, 13,900 at
  r = 20. A smoke test at 0.5 sees nothing in either case.
- **A small score shift, a large alert change: KONTOGRAPH, reproduced on public data.** On
  creditcard-fraud, labels move the mean HGB score by 1.3e-4 and change 13.6% of the alerts at
  the budget (KONTOGRAPH: 7.4e-8 and 12%); MLServer's LR moves it by 4.9e-4 and changes 15.5%.
- **Not every difference matters.** An FP32 tensor moves scores in 206 runs and changes no
  decision at any threshold or ratio; the forests' thread jitter changes none either.
- **A refusal is a silent miss for a client that fails open.** The NaN token and MLflow's FP32
  refusal lose every alert in the refused bodies: cost up 51% to 127% (median) at the three
  points.

## The gate against the usual checks (RQ4, week 5)

1,096 fault instances: the 1,036 recorded runs, each classed by the fault a team would name, and
60 injected here through the 0.17.0 servers (the two most correlated numeric features swapped in
the request; a retrain with another seed on 90% of the rows deployed in place of the validated
model). Each is judged by a smoke test, schema validation, MAE at three tolerances, an exact score
match, and the gate ([tables](results/rq4/tables.md), `parity faults`).

| check | catches (of 564 faults that change a decision) | false alarms (of 532 that change none) |
|---|---|---|
| smoke: the first row is answered | 92 (16%) | 0 |
| schema: the expected outputs, finite | 464 (82%) | 0 |
| MAE ≤ 1e-2 | 471 (84%) | 0 |
| MAE ≤ 1e-3 | 489 (87%) | 0 |
| MAE ≤ 1e-4 | 560 (99%) | 0 |
| exact score match | 564 (100%) | 115 (22%) |
| **the gate** | **564 (100%)** | **0** |

The gate's 100% is by definition: a fault that changes a decision on the golden set fails it. What
the table measures is everyone else. A smoke test catches only refusals and unloadable models.
Schema validation misses every fault that keeps the output's shape (MLServer, V1 null, the swap,
the retrain). MAE at the usual tolerances misses 13 to 16%, most of them on creditcard-fraud,
where scores are near zero and the mean says nothing about the alerts. A tolerance tight enough to
catch 99% works on this corpus because no harmless change here moves the mean score by more than
1e-4; nothing guarantees that elsewhere, and the gate needs no tolerance at all. An exact match
needs none either, and fails one harmless deployment in five.

What the gate does need is a golden set that holds a changed row. A fault that changes F of N rows
is in a uniform m-row golden set with probability 1 − C(N−F, m)/C(N, m): a median 15 to 446 rows
reach 95% per fault class, but the creditcard-fraud cases that change 3 to 12 rows of 56,962 need
up to 36,000. For rare-positive data, a golden set should be drawn around the decision boundary,
not uniformly; that is the next change to the bundle.

**On Charmed Kubeflow 1.11** ([the runs](results/rq4/ckf-gated-deploy.md)) the same validated
model was deployed three ways by `pipelines/gated_deploy.yaml`. All three InferenceServices became
Ready and answered every row. The gate promoted the faithful one (`PREDICT_PROBA=true`) and
blocked the runtime's default (1,233 of 5,000 rows decided differently, cost +75%) and
`protocolVersion: v2`, where Charmed Kubeflow picks MLServer 1.5.0 (745 rows, cost +20%).
Neither blocked deployment changes a decision at 0.5.

**Before KServe 0.22** ([results](results/upgrade/README.md)): the corpus on the v0.22.0-rc1
servers, gated model by model. They keep scikit-learn 1.5.2, XGBoost 2.1.4 and LightGBM 4.6.0
and move NumPy (2.4.6), SciPy (1.17.1) and OpenBLAS (0.3.31); all 30 models pass, as on 0.17.0.

## Roadmap

| Week | Work |
|---|---|
| W1 (16-22 Nov) | Corpus, repository, reference path. **Done** |
| W2 (23-29 Nov) | Container harness: upstream `sklearnserver` / `xgbserver` / `lgbserver` and Canonical's rocks vs the reference over V1 and V2 REST; first comparison tables; design doc. **Done** |
| W3 (30 Nov-6 Dec) | `InferenceService` path on Charmed Kubeflow; MLServer, `huggingfaceserver`, gRPC, batch sizes; the full RQ1 matrix. **Done** |
| W4 (7-13 Dec) | RQ2: ablate every divergence to a root cause (`parity triage`, `parity repro`); issues upstream; the serving-fidelity UAT proposal. **Done** |
| W5 (14-20 Dec) | RQ3: decision flips, alert churn and cost at operating points; RQ4: the gate against the usual checks on 1,096 faults, the KFP components on Charmed Kubeflow, KServe v0.22.0-rc1 checked. **Done** |
| W6-W7 | Paper, v0.1 release, arXiv on 28 December |

## Development

```bash
uv sync                    # add --extra text for the transformer models
uv run pytest              # includes a lossless round-trip test for every model family
docker pull docker.io/kserve/sklearnserver:v0.17.0
uv run pytest -m docker    # end to end through a real sklearnserver (skipped without the image)
uv run ruff check . && uv run ruff format --check . && uv run pyright
uv run --no-project --with "kfp[kubernetes]==2.16.1" python pipelines/pipeline.py --check
```

The gate needs only the core install (NumPy, pandas, pyarrow, pydantic, requests, typer); the
study's libraries (MLflow, scikit-learn, XGBoost, LightGBM, gRPC) are the `research` extra, which
`uv sync` installs. kfp is not a dependency: its protobuf pin conflicts with the gRPC stubs', and
the components import parity only inside the pod.

## Licence

Apache-2.0. Datasets and models are fetched from OpenML and Hugging Face under their own
licences (listed in [docs/corpus.md](docs/corpus.md)); this repository redistributes no rows.
