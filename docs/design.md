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
change? On public data, this replicates the measurement in KONTOGRAPH, where an ONNX export that
moved the mean score by 7.4e-8 changed 0.26% of decisions and 12% of alerts.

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

A *serving path* is everything between the artifact and the returned number. Its id names it,
e.g. `rock.proba.v2-fp32.null.b32`.

| Path | What it adds | Status |
|---|---|---|
| **Container** ([`serving/`](../src/parity/serving/)) | the model-server image, its libraries, the server's decoding, the protocol | **W2, done** |
| **InferenceService on Charmed Kubeflow** | the storage initializer, Knative or raw deployment, Istio, the ingress | W3 |
| **MLServer** (`kserve-mlserver`, upstream `seldonio/mlserver:1.5.0`) | a second implementation of V2, and MLflow's own flavor loader | W3 |
| **huggingfaceserver** (CPU rock, Python 3.10 + IPEX) | tokenisers, padding, batching for the text models | W3 |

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

### 4.2 Factors and levels

| Factor | Levels | Tier | Where measured |
|---|---|---|---|
| Image | upstream `kserve/<runtime>:v0.17.0`; Canonical rock (the charm's default) | implementation | container (W2) |
| Protocol | V1 REST; V2 REST; V2 gRPC (W3) | implementation | container |
| V2 tensor datatype | FP64; FP32 | FP32 is configuration | container |
| Missing value on the wire | `null`; `NaN` token | `NaN` is configuration | container |
| Output method (sklearnserver) | `predict_proba` (`PREDICT_PROBA=true`); `predict` (the default) | `predict` is configuration | container |
| Batch size | 32; 1 and others (W3) | implementation | container |
| Deployment | container; InferenceService on CKF | implementation | W3 |
| Library versions | aligned (as now); skewed | RQ4 fault | W5 |

The container matrix is full factorial over image × protocol × datatype × method at batch 32 with
`null` (288 runs). The `NaN` token is measured where it can matter (the two datasets with missing
values), and the batch-size sweep is added in W3.

### 4.3 What "faithful" means on the wire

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

For each divergence, change one stage at a time until it disappears. The stages, in the order they
are tried:

1. **Transport**: same request, decoded in process exactly as the server decodes it
   (`np.array(instances)` for V1, `np.array(data, dtype=...)` for V2).
2. **Image**: upstream vs rock on the same path.
3. **Library version**: the reference's lock vs the image's `pip freeze`.
4. **Datatype, method, batch size**: one level at a time.
5. **Format conversion**: native artifact vs the exported one (LightGBM).

The stage whose change removes the divergence is the cause. The output of each triage is the
smallest reproduction (one model, one row, one request) and a classification against the design's
table of stages. Each confirmed cause in Canonical's code, or in the upstream code it ships, becomes
an issue with that reproduction (§11).

**A worked case from W2.** adult/lr over V1 diverges on both images (365 of 5,000 scores move, by up
to 0.126, and 10-11 decisions flip per operating point), while V2 FP64 doesn't. Stage 1 explains all
of it. One missing value written as `null` makes KServe's `np.array(instances)` an object array
holding `None`. scikit-learn's `SimpleImputer(missing_values=np.nan)` doesn't treat `None` as
missing, so a missing categorical reaches `OneHotEncoder(handle_unknown="ignore")` as an unseen
category and is encoded as all zeros. Scoring that object array in process reproduces the served
scores bit for bit, and the rows that move are exactly the rows with a missing categorical. The
forest, boosting models and XGBoost convert the object array to floats, so `None` becomes NaN and
they are unaffected.

## 7. Consequence (RQ3)

For every divergent run and every injected fault: decisions flipped at each operating point, the
change in alert volume, and the change in cost at the dataset's cost ratio (`r = 5`, varied from 1
to 20 as a sensitivity analysis). creditcard-fraud carries the KONTOGRAPH comparison: 0.17%
positives, alert-budget decisions, and the most float-sensitive inputs. Its golden set is the whole
test split, so the budget analysis has about 98 positives to work with.

## 8. The gate (RQ4)

A KFP v2 component, `fidelity_gate(model_uri, golden_set, isvc, thresholds, tolerance)`, sends the
golden set to a candidate InferenceService, compares decisions with the reference using this
comparator, logs the report to MLflow, and fails the pipeline if disagreement exceeds the tolerance.

**Fault classes**: every configuration factor in §4.2 (`predict` instead of `predict_proba`, FP32,
the `NaN` token), the transport divergence found in §6 (`null` over V1 into a pipeline with an
imputer), library-version skew between training and serving, permuted feature order, a changed
truncation length (text), and an artifact the server can't load (the compatibility probes:
[`compat.py`](../src/parity/serving/compat.py)).

**Baselines**: what teams check today. A smoke test (the server answers), schema validation (shape
and dtype), and a mean-absolute-error tolerance on scores. RQ4 reports, per fault, which checks
catch it. The expected story is that MAE misses decision flips that happen at small score
movements, and that the smoke test misses everything except unloadable artifacts.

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
- *Container vs pod.* The container path skips the storage initializer, Knative and Istio. The W3
  InferenceService path checks that the container results carry over.
- *One batch size so far.* Batch 32. A score that depends on batch composition (BLAS blocking in
  logistic regression, padding in transformers) is only visible in the W3 sweep.

**Construct.**
- *What counts as a divergence* is a choice (§2.3). The tier split keeps implementation and
  configuration apart, and the raw counts for both are published.
- *Operating points.* The cost ratio is published only for credit-g and assumed elsewhere, so RQ3
  varies it.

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
| W3 | InferenceService path on Charmed Kubeflow; MLServer, huggingfaceserver, gRPC, batch sizes; the full RQ1 matrix | |
| W4 | RQ2 triage of every divergence; issues upstream; the serving-fidelity UAT proposal | |
| W5 | RQ3; RQ4 gate and fault injection | |
| W6-W7 | Paper, v0.1, arXiv (28 December 2026) | |
