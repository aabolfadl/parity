# The parity guide

The [README](../README.md) covers the shortest path. This guide covers the rest: how the gate
judges a deployment, every option, using it in Kubeflow Pipelines, what usually makes it fail,
and how to reproduce the study behind it.

- [1. How the gate works](#1-how-the-gate-works)
- [2. Installing](#2-installing)
- [3. Writing a bundle](#3-writing-a-bundle)
- [4. Checking an endpoint](#4-checking-an-endpoint)
- [5. The gate in Kubeflow Pipelines](#5-the-gate-in-kubeflow-pipelines)
- [6. When the gate fails: the usual causes](#6-when-the-gate-fails-the-usual-causes)
- [7. Choosing a golden set](#7-choosing-a-golden-set)
- [8. Reproducing the study](#8-reproducing-the-study)
- [9. What the study found](#9-what-the-study-found)
- [10. Development](#10-development)

## 1. How the gate works

A model is validated in one place and served in another. Metrics are computed in a notebook or
a pipeline step, with the model loaded in-process. KServe then serves the same artifact through a
model-server image, over a wire protocol. Between the two sit library versions, a different base
image, JSON or binary encoding, float32 casts, batching and tokenisers. A health check or a smoke
test confirms that the server *answers*. The gate confirms that it makes the same **decisions**.

When validation is done, you freeze three things in a **bundle**:

1. the **golden rows**: a fixed set of inputs (features, optionally a label and a row id);
2. the **validated scores**: what the model gave each row, in process (P(positive) for a
   classifier);
3. the **operating points**: the thresholds you act on, such as 0.5, a cost-optimal threshold,
   or the one that meets an alert budget.

The gate replays the golden rows through the deployed endpoint, takes the positive-class score
from each answer, and compares the decision `score ≥ threshold` with the validated one, row by
row, at every operating point. It **passes** only if every row is answered and every decision
matches (or stays within a tolerance you set). It needs neither the model nor its libraries:
only the bundle and the endpoint.

The gate compares decisions, not scores, for two reasons. A score difference that changes no
decision is harmless, and a check on scores has to pick a tolerance that is either too tight
(false alarms on harmless changes) or too loose (missed faults when scores cluster near zero, as
in fraud data). And a decision that changes at your cost threshold may not change at 0.5, which is
where most smoke tests look.

The report also gives, for each operating point, the alerts before and after, the alert churn,
and the cost FP + r·FN on the golden labels (when the bundle has labels and a cost ratio). It
records what the usual checks would have said (smoke, schema, mean absolute error), so you can see
what they miss.

## 2. Installing

```bash
pip install serving-parity                 # the gate: check an endpoint, write a bundle from scores
pip install "serving-parity[mlflow]"       # + score the golden rows with an MLflow model
```

Python 3.11 or later. The core install is small (NumPy, pandas, pyarrow, pydantic, requests,
typer). The other extras are for reproducing the study: `research` (MLflow, scikit-learn,
XGBoost, LightGBM, gRPC, at the versions inside the KServe 0.17 servers), `text` (torch,
transformers) and `cluster` (boto3).

To score with an MLflow model, the model's own library must also be installed (scikit-learn,
XGBoost or LightGBM), at the version it was trained with.

## 3. Writing a bundle

Write the bundle where the model was validated, from the same model object or artifact.

### From the command line

```bash
parity gate bundle golden.parquet -o bundle/ \
  --model models:/fraud/3 \
  --threshold fixed=0.5 --threshold cost=0.149 --threshold budget=0.408 \
  --label is_fraud --id txn_id --cost-ratio 5
```

| Option | Meaning |
|---|---|
| `GOLDEN` | The golden rows, `.parquet` or `.csv`. Features must be numeric (encode categories first, the way the served model expects them). Missing values are allowed. |
| `-o, --out` | The bundle directory to write. |
| `--model URI` | An MLflow model URI (`models:/name/version`, `runs:/id/model`, a path). parity loads it in process and scores the rows. Supported flavors: sklearn, xgboost, lightgbm. Needs the `mlflow` extra. |
| `--scores COL` | Instead of `--model`: a column that already holds the validated scores. Use this for any other framework. |
| `--threshold` | An operating point, `NAME=VALUE`, repeatable. A bare value is named `t1`, `t2`, … Default: `fixed=0.5`. |
| `--label COL` | A 0/1 label column. Adds alerts, churn and cost to the report. |
| `--id COL` | A row-id column (unique). Default: the row number. |
| `--feature COL` | The feature columns in the model's order, repeatable. Default: every column except the label, the id and the scores. |
| `--cost-ratio R` | The cost of a missed positive in false alarms; the report prices each point as FP + R·FN. Needs `--label`. |
| `--positive-index` | The positive class's column in the model's `predict_proba` (default 1). |
| `--outputs N` | Outputs per row a faithful answer has, for the schema check. With `--model` it is read from the model. |
| `--wire` | How the gate encodes requests: `v2-fp64` (default) or `v1`. |

### From Python

```python
from parity import gate

bundle = gate.bundle_from_table(
    golden_df,                       # features, plus the label and id columns
    scores=model.predict_proba(golden_df[features])[:, 1],
    thresholds={"fixed": 0.5, "cost": 0.149, "budget": 0.408},
    features=features, label="is_fraud", row_id="txn_id",
    cost_ratio=5.0, expected_outputs=2,
)
gate.write_bundle(bundle, "bundle/")
gate.log_bundle(bundle)              # or: into the active MLflow run, under fidelity/
```

`gate.Bundle(row_ids=..., X=..., reference=..., feature_names=..., thresholds=..., labels=...,
cost_ratio=..., expected_outputs=...)` builds one from arrays directly.

### The bundle format (version 1)

| File | Contents |
|---|---|
| `golden.parquet` | `row_id`, `label` (optional), then the features in the model's column order |
| `reference.parquet` | `row_id`, `score`: the validated score for each row |
| `fidelity.json` | the format version, the thresholds, the request encoding, the expected outputs, the cost ratio, and free-form `meta` |

Logged to MLflow, the bundle sits under `fidelity/` next to the model, so a deployment step can
fetch both from the same run.

## 4. Checking an endpoint

```bash
parity gate check -b bundle/ --url http://fraud.models.example.com --model-name fraud \
  --markdown report.md --report report.json
```

| Option | Meaning |
|---|---|
| `-b, --bundle` | The bundle directory. |
| `--url` | The endpoint's base URL (the gate adds `/v1/models/<name>:predict` or `/v2/models/<name>/infer`). |
| `--model-name` | The served model's name. |
| `--wire` | `v1`, `v2-fp64` or `v2-fp32`. Default: the bundle's. |
| `--batch-size` | Rows per request (default 32). |
| `--header Name=value` | A request header, repeatable: a `Host` for Knative's gateway, an `Authorization` token. |
| `--output NAME` | A V2 output to ask for, repeatable. MLServer's scikit-learn runtime needs `--output predict_proba`. |
| `--max-flips N` | Decisions allowed to differ per operating point (default 0). |
| `--report`, `--markdown` | Write the report as JSON or Markdown. |

The exit code is 0 if the gate passes and 1 if it fails, so it can stop a CI job or a deploy
script.

An InferenceService behind Knative's local gateway, from inside the cluster:

```bash
parity gate check -b bundle/ \
  --url http://knative-local-gateway.istio-system.svc.cluster.local \
  --header Host=fraud.my-profile.svc.cluster.local --model-name fraud
```

The output for a logistic regression on UCI Adult, deployed on Charmed Kubeflow 1.11 with the
sklearn runtime's defaults (it returns labels, not probabilities):

```
Fidelity gate: **FAIL**. 5,000 golden rows, 5,000 answered, 0 refused; 1,233 would not get the validated decision.

| operating point | threshold | decisions flipped | alerts (validated → served) | alert churn | cost, FP + r·FN (validated → served) |
|---|---|---|---|---|---|
| fixed | 0.5 | 0 | 951 → 951 | 0.0% | 2,725 → 2,725 (r = 5) |
| cost | 0.14947 | 1,233 | 2,184 → 951 | 56.5% | 1,558 → 2,725 (r = 5) |
| budget | 0.408218 | 222 | 1,173 → 951 | 18.9% | 2,341 → 2,725 (r = 5) |
```

Every decision at 0.5 is right, so a smoke test passes. A quarter of the decisions at the
cost-optimal threshold are not, and the cost rises by 75%.

From Python:

```python
report = gate.check(gate.load_bundle("bundle/"), "http://fraud.example.com", "fraud",
                    tolerance=gate.Tolerance(max_flips=0))
report.passed, report.rows_changed, report.operating_points["cost"].flips
print(report.to_markdown())
```

## 5. The gate in Kubeflow Pipelines

Two KFP v2 components, compiled to YAML and attached to each release:

| Component | Inputs | Outputs |
|---|---|---|
| [`fidelity_gate`](../pipelines/fidelity_gate.yaml) | `bundle` (artifact: a bundle directory), `url`, `model_name`; optional `host` (sent as the Host header), `outputs` (comma-separated V2 outputs), `wire`, `max_flips`, `max_failed_rows` | `passed` (bool), `summary` (str), `report` (Markdown), `metrics` |
| [`require_fidelity`](../pipelines/require_fidelity.yaml) | `passed`, `summary` | fails the run when `passed` is false |

`fidelity_gate` always succeeds, so its report and metrics are kept even when the gate fails (KFP
keeps no output artifacts from a failed step). `require_fidelity` is what stops the run; put
promotion after it.

```python
from kfp import components, dsl

BASE = "https://raw.githubusercontent.com/aabolfadl/parity/v0.1.0/pipelines"
fidelity_gate = components.load_component_from_url(f"{BASE}/fidelity_gate.yaml")
require_fidelity = components.load_component_from_url(f"{BASE}/require_fidelity.yaml")

@dsl.pipeline
def deploy_with_gate(...):
    trained = train_and_validate(...)          # writes the bundle: gate.write_bundle(b, bundle.path)
    deployed = deploy(...)                     # your InferenceService step
    gate = fidelity_gate(bundle=trained.outputs["bundle"], url=deployed.outputs["url"],
                         host=deployed.outputs["host"], model_name="fraud")
    required = require_fidelity(passed=gate.outputs["passed"], summary=gate.outputs["summary"])
    promote(...).after(required)
```

The components install parity from the v0.1.0 release inside the pod (`python:3.11-slim`), so
the pod needs to reach GitHub or a mirror. kfp itself is not a dependency of parity.

[`pipelines/gated_deploy.yaml`](../pipelines/gated_deploy.yaml) is a complete example for
Charmed Kubeflow (source: [`pipelines/pipeline.py`](../pipelines/pipeline.py)). It trains a
logistic regression on UCI Adult, chooses the thresholds on a calibration split, logs the model
and the bundle to the profile's MLflow, deploys an InferenceService, gates it, and sets an MLflow
alias only if the gate passed. Its `mode` parameter deploys the model one of three ways:

| `mode` | Deployment | Gate on Charmed Kubeflow 1.11 |
|---|---|---|
| `proba` | sklearn runtime with `PREDICT_PROBA=true` | **pass**, promoted |
| `default` | sklearn runtime as configured by default (returns labels) | **fail**: 1,233 of 5,000 rows, cost +75% |
| `v2` | `protocolVersion: v2` (KServe picks MLServer 1.5.0) | **fail**: 745 rows, cost +20% |

The runs are in [results/rq4/ckf-gated-deploy.md](../results/rq4/ckf-gated-deploy.md). MLflow
access uses the PodDefaults Charmed Kubeflow puts in every profile, so no credential appears in
the pipeline.

To compile the components yourself:

```bash
uv run --no-project --with "kfp[kubernetes]==2.16.1" python pipelines/pipeline.py
```

## 6. When the gate fails: the usual causes

These are the causes the study found on KServe 0.17 (Charmed Kubeflow 1.11), in the order a team
is likely to meet them. Section [9](#9-what-the-study-found) has the numbers.

| Symptom in the report | Likely cause | Fix |
|---|---|---|
| Decisions flip at your tuned thresholds but not at 0.5; served scores are all 0 or 1 | sklearnserver returns `predict()` (labels) unless `PREDICT_PROBA=true` | set `PREDICT_PROBA=true` on the InferenceService |
| Logistic-regression scores too extreme (served = sigmoid(2·logit)); or HistGradientBoosting fails to load | `protocolVersion: v2` makes KServe pick MLServer 1.5.0, which ships scikit-learn 1.4.1 | don't declare V2 for scikit-learn models on 0.17, or serve with a matching scikit-learn |
| A few rows with missing categorical values change, over V1 only | V1 JSON `null` becomes `None`, which `SimpleImputer` doesn't treat as missing ([kserve/kserve#6874](https://github.com/kserve/kserve/issues/6874)) | use V2, or impute `None` in the model |
| Every request containing a missing value is refused (HTTP 400) over V1 | the client wrote `NaN`; JSON has no NaN | send `null` (or use V2) |
| Scores move slightly, no decision flips | an FP32 request, or a one-row batch (BLAS picks another kernel) | nothing: the gate passes |
| Every row refused (HTTP 500) from MLServer's MLflow runtime | FP32 sent to a float64 signature | send FP64 |
| The server starts without a model | MLflow 3 saves scikit-learn and LightGBM models as `model.skops`; sklearnserver loads `model.pkl` or `.joblib`, lgbserver only a `.bst` booster | log scikit-learn models with `serialization_format="cloudpickle"`; give lgbserver `model.booster_.save_model("model.bst")` |

## 7. Choosing a golden set

The gate catches a fault only if the golden set holds a row the fault changes. A fault that
changes F of N rows is in a uniform m-row golden set with probability 1 − C(N−F, m)/C(N, m).
In the study, a median of 15 to 446 rows reached 95% detection, depending on the class of fault.
On credit-card fraud, where some faults changed 3 to 12 rows of 56,962, a uniform sample needs up
to 36,000.

- Use at least a few thousand rows when you can; the gate's cost is one replay.
- For rare positives, oversample rows near your thresholds and include every positive in the
  validation split: that is where a small score change becomes a different decision.
- Keep rows with missing values, extreme values and every category level: they exercise the
  encoder and the imputer, where serving paths differ.

## 8. Reproducing the study

The repository holds the study the gate came from: a 32-model corpus replayed through every path
a model can take to production on Charmed Kubeflow 1.11, compared decision by decision with the
in-process reference. The method is in [design.md](design.md), the corpus in
[corpus.md](corpus.md), and the paper in [paper/](../paper/).

### Setup

```bash
git clone https://github.com/aabolfadl/parity && cd parity
uv sync                        # Python 3.11, libraries pinned to the KServe 0.17 servers
uv sync --extra text           # optional: the two transformer classifiers
```

The training environment pins the exact library versions inside the KServe 0.17.0 servers
(scikit-learn 1.5.2, XGBoost 2.1.4, LightGBM 4.6.0, NumPy 2.2.4, torch 2.9.1, transformers
4.57.1) and MLflow 3.15.1, so version skew is a controlled factor rather than noise. Docker is
needed for the container paths; `kubectl` access to a Charmed Kubeflow cluster for the
InferenceService paths.

### The pipeline

```bash
uv run parity corpus build -d credit-g     # fetch, train 5 models, choose thresholds, log to MLflow
uv run parity reference -d credit-g        # reload every artifact; record scores and decisions
uv run parity serve -d credit-g            # replay through KServe's servers in Docker
uv run parity compare                      # compare every served run with the reference; tables
uv run parity triage                       # walk each divergent run to its cause, inside its image
uv run parity repro -p <path> -d credit-g -m lr --check   # one row, one request, one script
uv run parity consequence                  # alerts, churn and cost at every operating point
uv run parity faults --inject              # the gate against the usual checks on serving faults
```

`parity corpus build` with no `-d` builds all six tabular datasets (about 6 minutes on a laptop
CPU); `--text` adds the transformer classifiers. The full container matrix takes about 70 minutes
with the images pulled:

```bash
uv run parity serve                    # every build, V1/V2/gRPC, FP64/FP32, batch 32
uv run parity serve -d adult -d give-me-some-credit --missing nan --wire v1 --wire v2-fp64
uv run parity serve --image upstream --method proba --method native \
  --wire v1 --wire v2-fp64 --wire grpc-fp64 -b 1 --rows 1000
uv run parity compat
uv run parity compare                  # writes results/serving/
```

On a machine whose `kubectl` reaches the cluster (with a Kubeflow profile):

```bash
uv run --extra cluster parity isvc -n <profile>                               # tabular, three declarations
uv run --extra cluster parity isvc -n <profile> --variant hf -b 1 -b 8 -b 32  # text
uv run parity triage --where pod -n <profile>     # walk InferenceService runs in a pod per image
uv run parity triage-report                       # writes results/rq2/
```

To browse the runs: `uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db`.

### Checking a server image before it ships

```bash
uv run parity gate image docker.io/kserve/sklearnserver:v0.22.0-rc1   # 18 of 18 models pass
```

`parity gate image` serves every corpus model the image's runtime handles, the way the
`kserve-controller` charm's ServingRuntime runs the pod, and gates each one: a check a model-server
image's CI can run on every build. It needs the corpus built (`parity corpus build`).

### The corpus

Six tabular datasets from the standard benchmarks (TabArena, Grinsztajn et al.) and the reference
fraud dataset, each with five model families that KServe serves: logistic regression, random
forest, HistGradientBoosting, XGBoost and LightGBM. Two transformer classifiers for
`huggingfaceserver` make 32 models. [corpus/corpus.lock.json](../corpus/corpus.lock.json) pins the
encoded data, splits and golden rows by hash; a rebuild that doesn't reproduce them fails.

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

## 9. What the study found

1,150 served runs and 12.9 million replayed predictions on Charmed Kubeflow 1.11 (KServe 0.17),
in containers and as InferenceServices. All tables: [results/](../results/).

**The reference is stable.** All 32 models reload from MLflow and score bit-identically on every
reload, and the corpus rebuilds bit-identically from a fresh download. One exception, handled: a
random forest with `n_jobs > 1` sums tree probabilities in a non-deterministic order (1 to 3 ULP,
no decision flipped), so forests are scored single-threaded and that jitter is the noise floor.
([results/reference/](../results/reference/summary.csv))

**Serving paths** ([results/serving/tables.md](../results/serving/tables.md)):

| Served by | lr | rf | hgb | xgb | lgbm |
|---|---|---|---|---|---|
| Containers, every build (upstream, Canonical's rocks), V1/V2/gRPC | identical, except the V1 `null` case | within its own thread jitter | identical | identical | identical |
| InferenceService, default protocol | identical, except the V1 `null` case | within jitter | identical | identical | identical |
| InferenceService, `protocolVersion: v2` (MLServer 1.5.0) | **probabilities wrong on every row, 6/6 datasets** | within jitter | **fails to load, 6/6** | identical | identical |

- Canonical's rebuilt runtime images agree with KServe's upstream images bit for bit (up to a
  forest's own thread jitter).
- The sklearn runtime's default output (`predict()` labels) changes 0 to 56.5% of the decisions
  validated at the cost-optimal threshold, depending on the dataset, and almost none at 0.5.
- Declaring `protocolVersion: v2` switches scikit-learn models to MLServer 1.5.0 and scikit-learn
  1.4.1: a 1.5.2 logistic regression is scored as sigmoid(2·logit), and 3,860 decisions flip at
  the tuned thresholds across six datasets, none at 0.5.
- V1 JSON `null` reaches the model as `None`: 365 of 5,000 adult scores move, 10 to 11 decisions
  flip per operating point.
- gRPC is bit-identical; FP32 requests and one-row batches move scores but flip nothing; the text
  classifiers flip no label.

**Root causes** ([results/rq2/tables.md](../results/rq2/tables.md)). `parity triage` walks each
divergent run through the stages between the validated model and the response (machine, model
file, batch size, threads, the server's request decoding, the image's libraries, the runtime's
model class in process), changing one thing per step. All 187 divergent runs are explained in
process: HTTP, the pod, Knative and Istio add nothing.

| Cause | Runs | Decisions flipped | Where it went |
|---|---|---|---|
| MLServer 1.5.0's scikit-learn 1.4.1 (LR as sigmoid(2d); HGB can't load) | 42 | 7,720 | [canonical/kserve-operators#879](https://github.com/canonical/kserve-operators/issues/879) |
| V1 `null` is not imputed | 9 | 172 | [kserve/kserve#6874](https://github.com/kserve/kserve/issues/6874), [canonical/kserve-rocks#369](https://github.com/canonical/kserve-rocks/issues/369) |
| FP32 tensor, one-row batch, `NaN` token, FP32 to a float64 signature, a forest's thread jitter | 130 | 0 (or refused) | not bugs |
| Text: CPU, torch version, padding | 6 | 0 labels | not a bug |

Also reported: huggingfaceserver can't take sentence pairs
([kserve/kserve#6875](https://github.com/kserve/kserve/issues/6875),
[canonical/kserve-rocks#370](https://github.com/canonical/kserve-rocks/issues/370)); lgbserver's
`--nthread` never reaches LightGBM
([canonical/kserve-operators#869](https://github.com/canonical/kserve-operators/issues/869)); and a
serving-fidelity acceptance test is proposed in
[canonical/charmed-kubeflow-uats#349](https://github.com/canonical/charmed-kubeflow-uats/issues/349).

**Consequence** ([results/rq3/tables.md](../results/rq3/tables.md)). The threshold a team runs
at decides what a fault costs. Labels instead of scores change 1,892 decisions at 0.5 and 263,214
at the cost-optimal threshold. On credit-card fraud, labels move HistGradientBoosting scores by a
mean absolute 2.0e-4 and change 13.6% of the alerts at the budget threshold. An FP32 request moves
scores in 206 runs and changes no decision at any threshold. A refused request is a silent miss
for a client that fails open: cost up 51% to 127%.

**The gate against the usual checks** ([results/rq4/tables.md](../results/rq4/tables.md)), on
1,096 faults:

| Check | Catches (of 564 faults that change a decision) | False alarms (of 532 that change none) |
|---|---|---|
| smoke: the first row is answered | 92 (16%) | 0 |
| schema: the expected outputs, finite | 464 (82%) | 0 |
| MAE ≤ 1e-2 | 471 (84%) | 0 |
| MAE ≤ 1e-3 | 489 (87%) | 0 |
| MAE ≤ 1e-4 | 560 (99%) | 0 |
| exact score match | 564 (100%) | 115 (22%) |
| **the gate** | **564 (100%)** | **0** |

The gate's 100% is by definition (a fault that changes a decision on the golden set fails it);
what the table measures is the other checks. A tolerance tight enough to catch 99% works on this
corpus, but nothing guarantees that elsewhere, and the gate needs no tolerance.

**KServe 0.22.** The corpus on the v0.22.0-rc1 servers, gated model by model: all 30 tabular
models pass, as on 0.17.0 ([results/upgrade/](../results/upgrade/README.md)).

## 10. Development

```bash
uv sync
uv run pytest                    # includes a lossless round-trip test for every model family
docker pull docker.io/kserve/sklearnserver:v0.17.0
uv run pytest -m docker          # end to end through a real sklearnserver
uv run ruff check . && uv run ruff format --check . && uv run pyright
uv run --no-project --with "kfp[kubernetes]==2.16.1" python pipelines/pipeline.py --check
```

kfp is not a dependency: its protobuf pin conflicts with the gRPC stubs', and the components
import parity only inside the pod. Releases are built and published by
[`.github/workflows/release.yaml`](../.github/workflows/release.yaml) when a `v*` tag is pushed.
