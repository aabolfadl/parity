# parity: design

**Is the model you serve the model you validated?** On Charmed Kubeflow a model is validated in
one place (a notebook or a pipeline step, with the model loaded in-process) and served in
another (KServe, through a model-server image, over a wire protocol). parity replays the same
validation rows down every path a model can take to production and measures where the
*decisions* differ, why, and what it costs. It then ships that check as a Kubeflow Pipelines
gate that runs before a model is promoted.

This document fixes the questions, the definitions and the method, so that every number in the
results tables and in the paper has one meaning. What the corpus contains and why is in
[corpus.md](corpus.md). The measured results are in [results/](../results/).

Contents: [questions](#1-research-questions) · [definitions](#2-definitions) ·
[corpus](#3-corpus) · [paths](#4-paths-and-factors) · [comparator](#5-the-comparator) ·
[root causes](#6-root-causes-rq2) · [consequence](#7-consequence-rq3) · [gate](#8-the-gate-rq4) ·
[provenance](#9-provenance) · [threats](#10-threats-to-validity) · [status](#11-status)

## 1. Research questions

**RQ1 Prevalence.** Across the corpus (30 tabular models and two transformer classifiers) and the
serving configurations Charmed Kubeflow offers, how often do served outputs differ from the
in-process reference, at score level and at decision level?

RQ1 reports two tiers separately (§2.3). Its headline number counts only
*implementation-induced* divergences: the same faithful request getting a different answer
because of the image, its libraries or the transport. *Configuration-induced* differences
(a server's default output method, a client's tensor datatype) get their own tables and become
fault classes in RQ4.

**RQ2 Root causes.** For each divergence, which stage explains it? Stages are isolated by
ablation: change one at a time and see whether the divergence follows.

**RQ3 Consequence.** At realistic operating points (a fixed threshold, the cost-optimal
threshold, a top-*k* alert budget), how many decisions flip, and how do alert volume and cost
change? On public data, this replicates the measurement in KONTOGRAPH, where an ONNX export with
a mean absolute score difference of 7.4e-8 changed 0.26% of decisions and 12% of alerts.

**RQ4 The gate.** Inject serving faults: every configuration factor below, plus version skew,
permuted features and a changed truncation length. How many does a decision-level gate catch,
compared with the checks teams usually run (a smoke test, schema validation, a
mean-absolute-error tolerance)?

A null result for RQ1 is still a result: verified equivalence of Canonical's rocks and the
upstream images is evidence the team can cite. RQ3 and RQ4 stand on their own, because
configuration faults happen in practice whatever the images do.

## 2. Definitions

### 2.1 The reference

The reference is the logged MLflow artifact reloaded in-process, in the training environment, and
scored on the whole golden set in one call ([`reference.py`](../src/parity/reference.py)). The
training environment is pinned to the library versions inside the KServe 0.17 runtimes and to
MLflow 3.15.1 ([corpus.md, "The reference environment"](corpus.md#the-reference-environment)),
so version skew is a controlled factor, not background noise. For every row the reference
records:

- the score: P(positive) in the model's native dtype (float32 for XGBoost, float64 otherwise);
- the native `predict()` label and what `mlflow.pyfunc` returns;
- the decision at each frozen operating point: `score >= t`.

A random forest is scored single-threaded (`n_jobs=1`), which makes it bit-for-bit repeatable.

### 2.2 Operating points

Three thresholds per model, chosen on the calibration split from reference scores and then frozen:
**fixed** (0.5), **cost** (the calibration score minimising `FP + r·FN`, with `r = 5`, which is
published for credit-g and assumed elsewhere) and **budget** (the k-th highest calibration score,
with k set by the training prevalence). Served scores are judged against the same numbers, so a
decision difference is always caused by the score, never by the threshold.

### 2.3 Divergence, in two tiers

Every served run belongs to one tier ([`compare.classify`](../src/parity/compare.py)):

| Tier | A run is in it when | A difference means |
|---|---|---|
| **implementation** | the request is faithful: scores requested (`PREDICT_PROBA=true`, or a server that always returns them), float64 inputs (V1, or V2 with `FP64`), missing values written as JSON `null` | the image, its libraries, the server's decoding, or the transport changed the answer |
| **configuration** | one or more factors differ from a faithful request: `predict-default` (sklearnserver's default output), `fp32` (a V2 tensor declared FP32), `nan-token` (a missing value written as the non-JSON token `NaN`) | a deployment or client choice changed what the model computes or returns |

A run **diverges** if any decision flips at any operating point, if any row is refused, or if a
score differs by more than the model's noise floor (§2.4). Score differences within the noise floor
are reported but are not divergences.

### 2.4 Noise floor

Some models aren't deterministic as logged. scikit-learn's forest `predict_proba` adds per-tree
probabilities from several threads in whatever order they finish, so with the pickled `n_jobs` a
few rows move by 1-3 ULP between identical calls. sklearnserver runs the forest exactly that way.
The floor for each such model is measured in process over **50 as-logged calls** and stored with
the reference (`threading_noise`: the rows that ever moved, the most in one call, and the largest
ULP distance). Fifty, because 5 calls saw at most 2 ULP, and a served forest then showed 3. Every
other model in the corpus is bit-for-bit repeatable, so its floor is zero.

## 3. Corpus

Six tabular binary-classification datasets (credit-g, bank-marketing, credit-default,
give-me-some-credit, adult, creditcard-fraud) × five families with a KServe server (logistic
regression, random forest, HistGradientBoosting, XGBoost, LightGBM), plus two transformer
classifiers for `huggingfaceserver` (SST-2 DistilBERT, an MNLI DeBERTa-v3 cross-encoder): 32
models. Golden sets are 5,000 test rows per dataset (all 200 for credit-g, all 56,962 for
creditcard-fraud, 872 and 1,000 for the text tasks), never seen in training or threshold
selection, and pinned by hash in `corpus/corpus.lock.json`. Between them the datasets cover
every input property the design names as a possible cause of divergence: full-mantissa floats,
an integer control, numeric and categorical missing values, categorical codes, and operating
points far from 0.5. Selection, licences and coverage: [corpus.md](corpus.md).

## 4. Paths and factors

A *serving path* is everything between the artifact and the returned number. Its id names it
([`paths.py`](../src/parity/serving/paths.py)):
`<deployment>.<server>.<source>.<method>.<wire>.<missing>.b<batch>[.rN]`, e.g.
`isvc.mlserver.upstream.proba.v2-fp64.null.b32`. A trailing `.rN` marks a replay of only the first
N golden rows (the batch-size-1 sweep).

| Path | What it adds | Status |
|---|---|---|
| **Container** ([`harness.py`](../src/parity/serving/harness.py)) | the model-server image, its libraries, the server's decoding, the protocol | W2; gRPC and batch sizes W3 |
| **InferenceService on Charmed Kubeflow 1.11** ([`isvc.py`](../src/parity/serving/isvc.py)) | how a user declares the model (which decides the runtime), the storage initializer, Knative, Istio's local gateway | **W3** |
| **MLServer 1.5.0** (`kserve-mlserver`, upstream `seldonio/mlserver:1.5.0`) | what KServe picks for `protocolVersion: v2` and for `modelFormat: mlflow` on CKF 1.11 | **W3**, via InferenceServices |
| **huggingfaceserver** (CPU rock) | tokenisers, padding, batching, output rounding for the text models | **W3**, via InferenceServices |

### 4.1 The container path

Each container is started the way the `kserve-controller` charm's `ServingRuntime` starts the pod
([`runtimes.py`](../src/parity/serving/runtimes.py)): the image's own entrypoint (`pebble enter`
for a rock), the same arguments (`--nthread=1` for XGBoost and LightGBM), the model at
`/mnt/models` read-only, 1 CPU, 2 GiB, the image's non-root user, no capabilities. The model
directory is the MLflow artifact directory exactly as logged, which is what an InferenceService's
`storageUri` points at. The one exception is LightGBM: lgbserver only loads `*.bst`, so the booster
is exported, and the export is checked in process to be bit-identical on every golden row before it
is served ([`staging.py`](../src/parity/serving/staging.py)). The container's full `docker run`
command is stored with every result.

### 4.2 The InferenceService path

On the MP2 cluster (Charmed Kubeflow 1.11, `kserve-controller` 0.17/stable), each model is
uploaded to the profile's MinIO and declared as an InferenceService the way the MP2 runbook and
CKF's UATs declare one: `serviceAccountName: kserve-controller-s3`, no Istio sidecar on the
predictor, one replica, the runtime's own 1 CPU and 2 GiB, and **no runtime named**, so KServe
chooses as it does for a user. Four declarations per model:

| Variant | Declared as | Runtime KServe chose on CKF 1.11 |
|---|---|---|
| v1 | native `modelFormat`, default protocol (sklearn with and without `PREDICT_PROBA`) | the format's KServe server (the stable channel's rock) |
| v2 | native `modelFormat`, `protocolVersion: v2` | **MLServer 1.5.0** (priority 2 beats the KServe servers' 1) |
| mlflow | `modelFormat: mlflow` | MLServer's MLflow runtime |
| hf | `modelFormat: huggingface`, one InferenceService per output flag | huggingfaceserver (rock) |

Requests go to `knative-local-gateway` with the InferenceService's cluster-local host name: the
route a notebook's request takes, without the user-facing ingress and its Dex authentication.
The runtime and image digests the cluster actually used, and the predictor's own environment
(probed inside the pod), are recorded with every run. gRPC is not measured here: no
ClusterServingRuntime for sklearn, xgboost or lightgbm lists `grpc-v2`, on CKF or upstream, and
KServe refuses the InferenceService (`NoSupportingRuntime`, or "runtime does not support specified
protocol version" when one is named).

### 4.3 Factors and levels

| Factor | Levels | Tier | Where measured |
|---|---|---|---|
| Image | upstream `kserve/<runtime>:v0.17.0`; Canonical rock (main's default); Canonical rock as CKF 1.11 deploys it | implementation | container; InferenceService |
| Declaration | default protocol; `protocolVersion: v2`; `modelFormat: mlflow` (decides the runtime) | implementation | InferenceService |
| Protocol | V1 REST; V2 REST; V2 gRPC | implementation | container (gRPC); InferenceService (REST) |
| V2 tensor datatype | FP64; FP32 | FP32 is configuration | container |
| Missing value on the wire | `null`; `NaN` token | `NaN` is configuration | container |
| Output method (sklearnserver) | `predict_proba` (`PREDICT_PROBA=true`); `predict` (the default) | `predict` is configuration | container |
| Batch size | 32; 1 (first 1,000 golden rows); text: 1, 8, 32 | implementation | container; InferenceService (text) |
| Deployment | container; InferenceService on CKF | implementation | both |
| Library versions | aligned (as now); skewed | RQ4 fault | W5 |

The container matrix is full factorial over image × protocol × datatype × method at batch 32 with
`null` (V1, V2 and gRPC, FP64 and FP32). The `NaN` token is measured where it can matter (the two
datasets with missing values), and batch size 1 on the faithful wires.

### 4.4 What "faithful" means on the wire

Floats are written with the shortest representation that round-trips, so a float64 arrives bit for
bit, and responses are parsed the same way ([`protocol.py`](../src/parity/serving/protocol.py),
tested). KServe 0.17 parses V1 bodies with orjson (strict JSON: a `NaN` token is rejected) and V2
bodies with FastAPI's parser, builds V1 input with `np.array(instances)` (dtype inferred), and V2
input with `np.array(data, dtype=<datatype>)`. These details turn out to matter (§6).

## 5. The comparator

[`compare.py`](../src/parity/compare.py) compares every served run with the reference, row by row.

**Score runs.** Rows bit-identical to the reference; the largest distance in ULPs, counted in the
served precision (float32 for XGBoost and for any run whose V2 response declares FP32, where the
reference is rounded to float32 first); the largest absolute and relative difference; Kendall's τ
(rank agreement for top-*k* alerting). Per operating point: decisions flipped, split into new and
lost alerts, and the flip rate with a **Wilson 95% interval**. The Wilson interval stays sensible at
zero flips: 0 of 5,000 bounds the rate below 0.077%.

**Label runs** (sklearnserver's default). *Fidelity*: rows whose served label differs from the
reference's own `predict()`. *Semantics*: rows whose served label differs from the validated
decision at each operating point.

**Upstream vs rock.** The two images' outputs on the same path are also compared directly, which
separates "the rock differs from upstream" from "both differ from the reference".

**Refused rows** are failures, never agreement.

## 6. Root causes (RQ2)

For each divergent run, `parity triage` recomputes the answer at every stage between the validated
model and the served response, changing one thing per step, and compares each step bit for bit with
the one before it:

| step | what changes | where it runs |
|---|---|---|
| machine | the reference procedure on the machine triage runs on (zero where the reference was built; a CPU effect on a cluster node) | host |
| format | the file the runtime loads (the pickle, the exported booster) instead of MLflow's loader | host |
| batch | the served batch size | host |
| threads | the model's as-logged thread settings (a forest's pickled `n_jobs`) | host |
| transport | the rows the server hands the model: each request body *as sent*, decoded by the server's own decoder inside the serving image, then scored on the host | image, then host |
| environment | the same decoded rows scored inside the image (its libraries, its BLAS) | image |
| server | the runtime's own model class, in process inside the image, on the request bodies | image |
| deployment | what was served over HTTP (container, pod, Knative, Istio, the node) | recorded |

The image is the one the run was served from, by digest: `docker run` for a container run, a pod on
the cluster for an InferenceService. Inside it, a standard-library runner executes a list of
operations with the image's own Python, after applying the environment the image's Pebble layers
give the server's service (a rock's `PYTHONPATH`, `HF_HOME`), so modules resolve as they do when
the server starts. Two single-change checks confirm the attribution the way §1 asks: *transport
alone* (the decoded rows, everything else the reference's) and *environment alone* (the
reference's float64 rows, scored inside the image).

**Attribution.** The cause is the first step that fails; else the first step whose change flips a
decision at an operating point; else the step that moves the most rows. A forest's steps are judged
against its measured thread-jitter floor (§2.4). A run is *explained in process* when the server
step returns what was served (rows and failures alike), so nothing between the model call and the
client adds to it.

**Failures are per request.** A server refuses a body, not a run: a V1 body holding a `NaN` token is
refused while the rest are answered. The walk decodes and serves each body separately, fails that
body's rows (NaN, never agreement, as in §5), and counts the rows each step fails as well as the rows
it moves. A step that changes which rows fail is a contributor.

**The smallest reproduction.** `parity repro` turns a triaged run into something a maintainer can run
with only Docker and curl: the model files the server loaded, the one row the divergence moves most
(a flipped decision first, then a row the cause step moves, then the largest difference), encoded
exactly as the run encoded it, and a script that starts the image by digest with the runtime's
arguments and environment. `--check` starts that server and compares the answer bit for bit with
the value the run recorded; when one row doesn't reproduce it (an effect of the batch), the batch the
row travelled in is used instead. Each confirmed cause in Canonical's code, or in the upstream code
it ships, becomes an issue with such a reproduction (§11).

**A worked case from W2.** adult/lr over V1 diverges on both images (365 of 5,000 scores move, by up
to 0.126, and 10-11 decisions flip per operating point), while V2 FP64 doesn't. Stage 1 explains all
of it. One missing value written as `null` makes KServe's `np.array(instances)` an object array
holding `None`. scikit-learn's `SimpleImputer(missing_values=np.nan)` doesn't treat `None` as
missing, so a missing categorical reaches `OneHotEncoder(handle_unknown="ignore")` as an unseen
category and is encoded as all zeros. Scoring that object array in process reproduces the served
scores bit for bit, and the rows that move are exactly the rows with a missing categorical. The
forest, boosting models and XGBoost convert the object array to floats, so `None` becomes NaN and
they are unaffected. The same 365 rows move end to end on Charmed Kubeflow (an InferenceService with
the stable rock, V1).

**Worked cases from W3.**

- *Version skew behind a protocol choice.* Declared with `protocolVersion: v2`, every scikit-learn,
  XGBoost and LightGBM model lands on MLServer 1.5.0 (scikit-learn 1.4.1, NumPy 1.26) instead of the
  KServe server (scikit-learn 1.5.2). LogisticRegression probabilities move on every row of every
  dataset, by up to 0.15. Stage-by-stage ablation in MLServer's environment: every preprocessing
  step (imputers, one-hot encoder, scaler) is identical; only `predict_proba` differs. scikit-learn
  1.5 pickles `multi_class='deprecated'`, which 1.4.1 doesn't know, so it takes the multinomial
  branch and returns `softmax([-d, d]) = sigmoid(2d)`; the served scores equal `sigmoid(2d)` to
  3e-16. Labels keep their sign, so `predict()` and decisions at 0.5 agree; every other threshold
  flips. HistGradientBoosting can't be unpickled at all: in a pipeline, scikit-learn 1.4.1 doesn't
  know 1.5's `_RemainderColsList`; on its own (the two all-numeric datasets, found by the W4 walks),
  NumPy 1.26 can't read the NumPy 2 `Generator` every fitted model keeps (`_feature_subsample_rng`).
- *Batch size in the model's own library.* LogisticRegression on dense inputs (credit-g,
  creditcard-fraud) scores batches of one or two rows differently from batches of eight or more
  (up to 18 ULP): scikit-learn does the same in process, and the served batch-1 scores equal the
  in-process batch-1 scores bit for bit. The cause is the BLAS kernel chosen for tiny matrices, not
  the server. Adult's pipeline produces a sparse matrix and is unaffected.

**Results (W4).** 181 tabular runs and 6 text runs were walked, and every one is explained in process;
none of the 40 faithful runs walked as controls shows a cause. The real divergences are the two
already found in RQ1 (MLServer 1.5.0's environment, #879; V1 `null`), and a second reason
HistGradientBoosting can't load on MLServer (NumPy 1.26 can't read NumPy 2's `Generator`). The
rest are configuration (FP32, a `NaN` token, the MLflow runtime refusing FP32), the model
library's own batch numerics, a forest's jitter and, for the transformers, the CPU, the torch
version and padding (up to 1.3e-5 in logits, no label flipped). The tables are in
[results/rq2/](../results/rq2/tables.md); each case's example walk ends with the `parity repro`
command that reproduces it from one row.

Three lessons for the method, each found by a walk that disagreed with itself and fixed before the
results above:

- *Build the server's model the way the server does.* The text walk first built huggingfaceserver's
  model class by hand and missed `do_lower_case=True`, which `__main__` sets and which, for an
  uncased tokenizer, also strips accents. Five SST-2 sentences with an accented letter then moved by
  up to 1.49 logits and the walk blamed the runtime. The server step now imports the server's
  `__main__` with the pod's own arguments and calls its `load_model()`.
- *Run in the image's service environment.* A rock's Pebble layer sets `PYTHONPATH` (and, for
  huggingfaceserver, `HF_HOME`); without it the server's own modules can't be imported.
- *Score what the method returns.* MLServer's XGBoost and LightGBM runtimes answer `predict` with
  labels; scoring the plain booster's probabilities there made a faithful control look divergent.
  The controls exist to catch exactly this.

## 7. Consequence (RQ3)

Built as [`consequence.py`](../src/parity/consequence.py) (`parity consequence`). Every recorded
tabular run is judged by the gate itself (§8): the gate's report on that run *is* the RQ3 row, so
the numbers are the ones a gate in front of that deployment would have printed. Per run and
operating point: decisions changed on answered rows, rows refused (a refused row raises no alert,
as a client that fails open would treat it), alerts added and lost, **alert churn** ((added +
lost) / validated alerts, KONTOGRAPH's measure), and the cost FP + r·FN on the golden labels.

**The cost ratio.** r = 5 is documented for credit-g only and assumed elsewhere. The cost-optimal
threshold is therefore chosen again on the calibration split for r in 1, 2, 5, 10, 20, and every
run judged at each. The calibration split is rebuilt from the pinned data and seed, and must give
the frozen cost and budget thresholds exactly before it is used (it does, for all 30 models), so
the sweep cannot quietly judge against different numbers.

**Faults, not paths.** Runs are grouped into the fault a team would name, first match wins:
the runtime can't load the model; the server or model refuses the request; labels instead of
scores; MLServer's scikit-learn 1.4.1 serves the model; V1 null into an imputer; an FP32 tensor;
one row per request; no fault. A run with two faults is counted once, under the one that dominates
what it serves.

### Results (W5)

[results/rq3/](../results/rq3/tables.md), 1,132 runs.

- *The operating point decides the consequence.* Labels instead of scores change 1,892 decisions at
  0.5 and 263,214 at the cost-optimal threshold. MLServer's LR (sigmoid(2d), §6) preserves the 0.5
  boundary exactly and changes 5,178 decisions at the cost threshold. Its consequence grows with
  r: 362 at r = 1, 13,900 at r = 20. A fault's cost is a property of the fault *and* the threshold,
  so a check at 0.5 is not a check.
- *KONTOGRAPH on public data.* On creditcard-fraud at the alert budget, labels move HGB scores by
  a mean absolute 2.0e-4 and change 13.6% of the alerts (0.021% of the decisions); MLServer's LR,
  5.6e-4 and 15.5%. KONTOGRAPH's ONNX export: 7.4e-8, 12% and 0.26%. The shape is the same: on
  rare-positive data the mean is set by the negatives, and the alerts sit in the tail.
- *Harmless differences exist.* FP32 tensors move scores in 206 runs and change no decision at any
  threshold or ratio. Forest jitter changes none either. A decision-level check passes them; an
  exact score check does not (§8).
- *Refusals cost the most.* A refused batch (the NaN token, the MLflow runtime's FP32 refusal) raises
  no alert for its rows. For a client that fails open, the median cost of the 56 refusing runs rises
  by 51%, 127% and 83% at the fixed, cost and budget points.

## 8. The gate (RQ4)

Built as [`gate.py`](../src/parity/gate.py), with [`bundles.py`](../src/parity/bundles.py) for the
corpus, [`faults.py`](../src/parity/faults.py) for RQ4 and
[`imagecheck.py`](../src/parity/imagecheck.py) for server images.

**The bundle.** What a gate needs from validation time, and nothing else: the golden rows (ids,
features, labels when known), the validated scores, the frozen thresholds, the cost ratio, the
positive class's column and the number of outputs a faithful answer has. Written as two Parquet
files and a JSON document (`gate.write_bundle`), or logged to the MLflow run next to the model
under `fidelity/` (`gate.log_bundle`). The gate never loads the model, so it runs without the
model's libraries: the core install is NumPy, pandas, pyarrow, pydantic, requests and typer.

**The check.** `gate.check` replays the golden set through the endpoint (V1 or V2 REST, named V2
outputs for MLServer, any headers) and `gate.evaluate` judges it. The verdict is the decision
check: every row answered and every decision the validated one, at every operating point (a
tolerance in flips or refused rows is available and off by default). The report also carries the
baseline checks, the score summary (rows moved, max and mean |Δ|, the mean shift), per-point alerts,
churn and cost, and `rows_changed`: the rows that would not get the validated decision.

**Where it runs.** `parity gate check` (exit status 1 on FAIL); the KFP components
`fidelity_gate` and `require_fidelity` ([`pipelines/`](../pipelines/pipeline.py)); `parity gate
image`, which gates every corpus model on a server image the way the charm's ServingRuntime runs
it. The KFP gate step always succeeds and returns `passed`, because KFP uploads no artifacts from a
failed step and the report matters most on a failure; `require_fidelity` fails the run after it.
The design's original signature (`fidelity_gate(model_uri, golden_set, isvc, thresholds,
tolerance)`) became a bundle, an endpoint and a tolerance: the bundle carries the golden set and
thresholds, and the model URI is not needed.

**Fault classes.** The recorded runs, classed as in §7: labels instead of scores, FP32, the NaN
token and the MLflow runtime's refusal, V1 null into an imputer, version skew (MLServer's
scikit-learn 1.4.1), an unloadable artifact; the faithful runs are the controls. Two more are
injected through the 0.17.0 servers: *permuted*, the two most correlated numeric features swapped
in the request (chosen from the data, not from the outcome: the mix-up a score check is least
likely to see), and *stale*, the same family retrained with another seed on 90% of the training
rows and deployed in place of the validated model. The changed truncation length for text is not
covered: the gate is tabular for now.

**Baselines.** A smoke test (the first golden row is answered), schema validation (the expected
number of finite outputs: what the deployment was asked for), MAE at 1e-2, 1e-3 and 1e-4 (every
row answered and mean |Δ| within the tolerance), and an exact score match. A check *catches* a
fault when it fails it; failing a fault that changes no decision is a false alarm.

**What is not circular.** On its own golden set the gate catches every fault that changes a
decision, by definition. Two things are measured instead: what the baselines do on the same
instances, and how large a golden set the gate needs. A fault that changes F of N rows is in a
uniform m-row golden set with probability 1 − C(N−F, m)/C(N, m), computed exactly.

### Results (W5)

[results/rq4/](../results/rq4/tables.md), 1,096 instances (1,036 recorded, 60 injected).

- Of the 564 that change a decision: smoke 16%, schema 82%, MAE 84% / 87% / 99% at 1e-2 / 1e-3 /
  1e-4, exact match 100%, the gate 100%. Of the 532 that change none: exact match fails 22%
  (FP32, jitter); no other check fails any.
- A mean averages a few changed rows into many unchanged ones. 76 of the 93 misses by MAE at 1e-2
  are on creditcard-fraud, where labels, a swap or a retrain move the mean by a median of 6e-4.
  The 1e-4 tolerance that catches 99% works because no harmless change in this corpus moves the
  mean by more; nothing makes that true in general, and the gate needs no tolerance.
- Schema validation misses every fault that keeps the output's shape: MLServer, V1 null, the swap
  and the retrain (0 of 76).
- Golden set size: the median instance is caught with 95% probability by 15 to 446 uniform rows,
  depending on the fault; the rare-positive instances that change 3 to 12 of 56,962 rows need up
  to 36,000. For such data the bundle should be drawn around the decision boundary (all validated
  alerts, rows near each threshold) rather than uniformly. That is the next change to the bundle.

**On Charmed Kubeflow 1.11** ([the runs](../results/rq4/ckf-gated-deploy.md)): `gated_deploy`
trained one model and deployed it three ways. All three InferenceServices became Ready and answered
every row. The gate promoted `PREDICT_PROBA=true`, blocked the runtime's default (1,233 of 5,000
rows, cost +75%) and blocked `protocolVersion: v2` (MLServer 1.5.0: 745 rows, cost +20%). None of
the three changes a decision at 0.5.

**Server images** ([results/upgrade/](../results/upgrade/README.md)): the corpus gated on the
KServe v0.22.0-rc1 servers before Charmed Kubeflow moves to them. All 30 models pass, as on
0.17.0; the new NumPy, SciPy and OpenBLAS change no score.

## 9. Provenance

Every number traces to the software that produced it. With every reference record:
package versions, BLAS and OpenMP thread pools, CPU model, thread environment variables and the git
commit. With every served run: the image digest (tags are resolved when the run starts), the
exact `docker run` command, the staged file's SHA-256, and the image's own probe, which lists every
installed distribution, NumPy's BLAS, the OS release and, for a rock, the SHA-256 of
`/usr/share/rocks/dpkg.query`. The corpus is pinned by content hash, and a rebuild that doesn't
reproduce it fails.

## 10. Threats to validity

**Internal.**
- *Thread jitter.* Forest floors are estimated from 50 calls. A served forest runs under a 1-CPU
  quota with eight threads, so it may finish them in orders the in-process estimate never saw. A
  forest difference above its floor is therefore checked by re-running before it is called a
  divergence.
- *Container vs pod.* The container path skips the storage initializer, Knative and Istio; the
  InferenceService path measures them, but enters at Knative's local gateway, not the user-facing
  ingress (Dex authentication, `istio-ingressgateway`).
- *Batch size 1 on a prefix.* The batch-1 sweep replays the first 1,000 golden rows per model, not
  all of them; a batch effect is a property of each row's computation, so a prefix shows it, but its
  rate is estimated on fewer rows.
- *Sentence pairs.* huggingfaceserver takes no pairs, so MNLI is sent as `premise [SEP] hypothesis`.
  For DeBERTa-v3 (no token-type embeddings) that is the pair encoding; for a model with token
  types it would not be.

**Construct.**
- *What counts as a divergence* is a choice (§2.3). The tier split keeps implementation and
  configuration apart, and the raw counts for both are published.
- *Operating points.* The cost ratio is published only for credit-g and assumed elsewhere, so RQ3
  varies it from 1 to 20.
- *Injected faults.* The permutation swaps the two most correlated numeric features, the retrain
  uses one other seed and 90% of the rows: one plausible instance of each fault per model, not a
  distribution of them. The fault rates in RQ4 are rates over this corpus's instances, not over
  faults in the wild.
- *The gate's catch rate* is 100% by definition on its own golden set; RQ4's evidence is the
  baselines' behaviour on the same instances and the golden-set size analysis.

**External.**
- *Corpus.* Tabular binary classification and two text classifiers, on CPU only. No images, no
  GPUs, no LLMs.
- *Versions.* KServe 0.17, MLflow 3.15, and the rocks the charm deploys as of November 2026. Rocks
  are rebuilt often, so results are tied to image digests, not tags.
- *Hardware.* One laptop CPU (Intel i7-8550U) for the container path. Numerics that depend on the
  instruction set (OpenBLAS kernels chosen at run time) may differ on other CPUs, so the W3 cloud VM
  run doubles as a second CPU.

**Conclusion.** Flip rates carry Wilson intervals, but with hundreds of runs no claim should rest on
one interval. The main claims are about whether a divergence exists and what causes it, and each is
confirmed by an in-process reproduction, not by a rate.

## 11. Status

| Week | Work | Status |
|---|---|---|
| W1 | Corpus, reference path, noise floor | done |
| W2 | Container harness; upstream images and rocks vs the reference; first tables; this document | done: [results/serving/](../results/serving/) |
| W3 | InferenceService path on Charmed Kubeflow; MLServer, huggingfaceserver, gRPC, batch sizes; the full RQ1 matrix | done: [results/serving/](../results/serving/) |
| W4 | RQ2 triage of every divergence; issues upstream; the serving-fidelity UAT proposal | done: [results/rq2/](../results/rq2/); filed: [kserve/kserve#6874](https://github.com/kserve/kserve/issues/6874), [#6875](https://github.com/kserve/kserve/issues/6875), [kserve-rocks#369](https://github.com/canonical/kserve-rocks/issues/369), [#370](https://github.com/canonical/kserve-rocks/issues/370), a [correction on kserve-operators#879](https://github.com/canonical/kserve-operators/issues/879#issuecomment-7678102403); UAT proposal [charmed-kubeflow-uats#349](https://github.com/canonical/charmed-kubeflow-uats/issues/349) |
| W5 | RQ3; RQ4 gate and fault injection; the gate as a product (CLI, KFP components, image check); KServe v0.22.0-rc1 | done: [results/rq3/](../results/rq3/tables.md), [results/rq4/](../results/rq4/tables.md), [Charmed Kubeflow runs](../results/rq4/ckf-gated-deploy.md), [results/upgrade/](../results/upgrade/README.md) |
| W6-W7 | Paper, v0.1, arXiv (28 December 2026) | |
