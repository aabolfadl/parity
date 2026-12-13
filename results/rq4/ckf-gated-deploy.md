# The gate on Charmed Kubeflow 1.11: one model, three deployments

`pipelines/gated_deploy.yaml` (parity b45178d), run three times on Charmed Kubeflow 1.11
(Canonical Kubernetes 1.32, KFP 2.16 SDK, MLflow 2.22, KServe 0.17) on 13 December 2026. Each run
trains the same logistic regression on UCI Adult (OpenML 1590, seed 20261121; test ROC AUC
0.906), freezes three operating points on a calibration split (fixed 0.5, cost-optimal for
FN = 5 x FP: 0.1495, an alert budget at the training positive rate: 0.4082), logs the model and
its gate bundle (5,000 golden rows from the test split) to the profile's MLflow, deploys an
InferenceService, gates it, and gives the MLflow version the `production` alias only if the
gate passed. The three runs differ in one InferenceService field.

| deployment | runtime Charmed Kubeflow chose (image) | gate | rows that would not get the validated decision | flips: fixed / cost / budget | alerts at the cost threshold | cost FP + 5·FN, validated → served | outcome |
|---|---|---|---|---|---|---|---|
| `env: PREDICT_PROBA=true` | sklearnserver rock (`charmedkubeflow/sklearnserver@sha256:497ad2dd`) | **pass** | 0 of 5,000 | 0 / 0 / 0 | 2,184 → 2,184 | 1,558 → 1,558 | promoted |
| no env (the runtime's default) | sklearnserver rock (same image) | **fail** | 1,233 of 5,000 | 0 / 1,233 / 222 | 2,184 → 951 | 1,558 → 2,725 (+75%) | not promoted |
| `protocolVersion: v2` | MLServer 1.5.0 (`seldonio/mlserver@sha256:b9c6c3e1`) | **fail** | 745 of 5,000 | 0 / 634 / 111 | 2,184 → 1,550 | 1,558 → 1,872 (+20%) | not promoted |

All three InferenceServices became Ready and answered every golden row: a smoke test passes all
three. Neither failing deployment changes a single decision at 0.5. The default deployment
returns labels, so every alert below 0.5 is lost; MLServer's scikit-learn 1.4.1 computes the
1.5.2 model's `predict_proba` as sigmoid(2d) (RQ2), which keeps the 0.5 boundary and moves every
other score. The mean score moved by -0.046 and -0.031.

What each run did, step by step: **train and validate** → **deploy InferenceService** →
**fidelity gate** (always succeeds; Markdown report, metrics, `passed`) → **require fidelity**
(fails the run when the gate did not pass) → **promote** (after it). The failing runs stop at
*require fidelity* with `not promoted: FAIL: 1233 of 5000 golden rows would not get the
validated decision (flips: fixed 0, cost 1233, budget 222; 0 refused)` and the v2 equivalent,
and the gate's report stays in the run, next to the metrics.

The first faithful run passed the gate, and its promote step then failed: MLflow's
`model-versions/create` call timed out. The VM had just been started, and MLflow's MySQL cluster
was still recovering from the full shutdown. Run again 15 minutes later, the same pipeline passed
the gate with the same report and promoted: `adult-lr version 1 is now @production`. That's four
runs in all: two blocked by the gate, one promoted, and one stopped by an infrastructure error
after it passed.

How the runs were submitted: a pod in the profile namespace with the `access-ml-pipeline`
PodDefault label and the `default-editor` service account, `kfp.Client()` (2.16.1), the
compiled YAML. The pipeline's MLflow steps use the `mlflow-server-minio` and `access-minio`
PodDefault labels; the InferenceServices use `kserve-controller-s3`. No credential is written in
the pipeline or here.
