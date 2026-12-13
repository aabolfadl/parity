# RQ2: root causes

Written by `parity triage-report` from the walks `parity triage` stores under `artifacts/triage/`. Each divergent run of RQ1 is recomputed at every stage between the validated model and the served answer, inside the image it was served from (by digest: `docker run` on the laptop, a pod on the cluster), changing one thing per step. See [docs/design.md §6](../../docs/design.md#6-root-causes-rq2).

## 1. Every divergence, by cause

181 divergent runs triaged. *Explained in process*: the runtime's own model class, called inside the image on the same request bodies, returns exactly what was served (bit for bit, or within a forest's thread-jitter floor), so nothing between the model call and the client (HTTP, the pod, Knative, Istio, the node) adds to it.

| case (what the walk found) | runs | datasets | models | servers | wires | explained in process | decisions flipped |
|---|---|---|---|---|---|---|---|
| transport: an FP32 tensor rounds every feature | 50 | 6 | hgb, lr | container/kserve/rock, container/kserve/rock-stable, container/kserve/upstream, isvc/kserve/rock-stable | grpc-fp32/native, v2-fp32/null | 50/50 | 0 |
| transport: the model refuses what the server decoded (MlflowException: dtype of input float32 does not match expected dtype float64) | 30 | 6 | hgb, lgbm, lr, rf, xgb | isvc/mlserver-mlflow/upstream | v2-fp32/null | 30/30 | 0 |
| environment: the model can't be loaded (AttributeError: Can't get attribute '_RemainderColsList' in sklearn.compose._column_transformer) | 20 | 4 | hgb | isvc/mlserver-mlflow/upstream, isvc/mlserver/upstream | v2-fp32/null, v2-fp64/null | 20/20 | 0 |
| batch: batch size 1 (the model library's own numerics) | 17 | 5 | lr | container/kserve/upstream | grpc-fp64/native, v1/null, v2-fp64/null | 17/17 | 0 |
| transport: the server refuses some of the bodies (InvalidInput: Unrecognized request format) | 16 | 1 | hgb, lgbm, lr, rf, xgb | container/kserve/rock, container/kserve/upstream | v1/nan | 16/16 | 0 |
| transport: the server refuses every body (InvalidInput: Unrecognized request format) | 16 | 1 | hgb, lgbm, lr, rf, xgb | container/kserve/rock, container/kserve/upstream | v1/nan | 16/16 | 0 |
| environment: mlserver image (scikit-learn 1.4.1.post1) | 12 | 6 | lr | isvc/mlserver/upstream | v2-fp32/null, v2-fp64/null | 12/12 | 7720 |
| environment: the model can't be loaded (ValueError: <class 'numpy.random._pcg64.PCG64'> is not a known BitGenerator module.) | 10 | 2 | hgb | isvc/mlserver-mlflow/upstream, isvc/mlserver/upstream | v2-fp32/null, v2-fp64/null | 10/10 | 0 |
| transport: V1 null becomes None, which imputers don't treat as missing | 9 | 1 | lr | container/kserve/rock, container/kserve/rock-stable, container/kserve/upstream, isvc/kserve/rock-stable | v1/null | 9/9 | 172 |
| none: within the forest's own thread jitter | 1 | 1 | rf | isvc/mlserver/upstream | v2-fp32/null | 1/1 | 0 |

## 2. Controls

40 runs RQ1 found faithful, walked the same way. The walk must find no cause in them: it found 40 without a cause.

## 3. One walk per case

### transport: V1 null becomes None, which imputers don't treat as missing

`container.kserve.rock.predict.v1.null.b32`, adult/lr (5,000 rows; image `sklearnserver:0.17.0-f21ce1c-20261110140307`; triaged by docker). *transport alone* reproduces the served answer.

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | - | labels 0 |  |
| format | 0 | 0 | - | labels 0 |  |
| batch | 0 | 0 | - | labels 0 |  |
| threads | 0 | 0 | - | labels 0 |  |
| transport | 10 | 0 | - | labels 10 | **cause** |
| environment | 0 | 0 | - | labels 10 |  |
| server | 0 | 0 | - | labels 10 |  |
| deployment | 0 | 0 | - | labels 10 |  |

One row, one request: `parity repro -p container.kserve.rock.predict.v1.null.b32 -d adult -m lr --check`.

### transport: an FP32 tensor rounds every feature

`container.kserve.rock.proba.v2-fp32.null.b32`, adult/lr (5,000 rows; image `sklearnserver:0.17.0-f21ce1c-20261110140307`; triaged by docker). *transport alone* reproduces the served answer.

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| format | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| batch | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| threads | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| transport | 4,974 | 0 | 1.6e+09 | fixed 0, cost 0, budget 0 | **cause** |
| environment | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| server | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| deployment | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |

One row, one request: `parity repro -p container.kserve.rock.proba.v2-fp32.null.b32 -d adult -m lr --check`.

### transport: the server refuses some of the bodies (InvalidInput: Unrecognized request format)

`container.kserve.rock.native.v1.nan.b32`, adult/lgbm (5,000 rows; image `lgbserver:0.17.0-1ddb2d3`; triaged by docker). *transport alone* reproduces the served answer; *environment alone* reproduces the served answer.

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| format | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| batch | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| threads | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| transport | 0 | 4,648 | 0 | fixed 0, cost 0, budget 0 | **cause** |
| environment | 0 | 4,648 | 0 | fixed 0, cost 0, budget 0 |  |
| server | 0 | 4,648 | 0 | fixed 0, cost 0, budget 0 |  |
| deployment | 0 | 4,648 | 0 | fixed 0, cost 0, budget 0 |  |

One row, one request: `parity repro -p container.kserve.rock.native.v1.nan.b32 -d adult -m lgbm --check`.

### transport: the server refuses every body (InvalidInput: Unrecognized request format)

`container.kserve.rock.native.v1.nan.b32`, give-me-some-credit/lgbm (5,000 rows; image `lgbserver:0.17.0-1ddb2d3`; triaged by docker). 

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| format | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| batch | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| threads | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| transport | - | all | - | - | **fails**: `InvalidInput: Unrecognized request format: unexpected character: line 1 column 333 (char 332)` |

One row, one request: `parity repro -p container.kserve.rock.native.v1.nan.b32 -d give-me-some-credit -m lgbm --check`.

### batch: batch size 1 (the model library's own numerics)

`container.kserve.upstream.proba.v1.null.b1.r1000`, bank-marketing/lr (1,000 rows; image `sklearnserver:v0.17.0`; triaged by docker). *transport alone* reproduces the served answer.

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| format | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| batch | 376 | 0 | 7 | fixed 0, cost 0, budget 0 | **cause** |
| threads | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| transport | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| environment | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| server | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| deployment | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |

One row, one request: `parity repro -p container.kserve.upstream.proba.v1.null.b1.r1000 -d bank-marketing -m lr --check`.

### transport: the model refuses what the server decoded (MlflowException: dtype of input float32 does not match expected dtype float64)

`isvc.mlserver-mlflow.upstream.predict.v2-fp32.null.b32`, adult/hgb (5,000 rows; image `mlserver@sha256:b9c6c3e1a4c31ea8714c28fb4d1708de7428f622892b7bb91b5af824c17d603e`; triaged by pod). 

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | - | labels 0 |  |
| format | 0 | 0 | - | labels 0 |  |
| batch | 0 | 0 | - | labels 0 |  |
| threads | 0 | 0 | - | labels 0 |  |
| transport | - | all | - | - | **fails**: `  8.00000e+00 3.80000e+01]]' with schema '[Tensor('float64', (-1, 14))]'. Error: dtype of input float32 does n` |

### environment: the model can't be loaded (AttributeError: Can't get attribute '_RemainderColsList' in sklearn.compose._column_transformer)

`isvc.mlserver-mlflow.upstream.predict.v2-fp64.null.b32`, adult/hgb (5,000 rows; image `mlserver@sha256:b9c6c3e1a4c31ea8714c28fb4d1708de7428f622892b7bb91b5af824c17d603e`; triaged by pod). 

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | - | labels 0 |  |
| format | 0 | 0 | - | labels 0 |  |
| batch | 0 | 0 | - | labels 0 |  |
| threads | 0 | 0 | - | labels 0 |  |
| transport | 0 | 0 | - | labels 0 |  |
| environment | - | all | - | - | **fails**: `AttributeError: Can't get attribute '_RemainderColsList' on <module 'sklearn.compose._column_transformer' from` |

### environment: the model can't be loaded (ValueError: <class 'numpy.random._pcg64.PCG64'> is not a known BitGenerator module.)

`isvc.mlserver-mlflow.upstream.predict.v2-fp64.null.b32`, creditcard-fraud/hgb (56,962 rows; image `mlserver@sha256:b9c6c3e1a4c31ea8714c28fb4d1708de7428f622892b7bb91b5af824c17d603e`; triaged by pod). 

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | - | labels 0 |  |
| format | 0 | 0 | - | labels 0 |  |
| batch | 0 | 0 | - | labels 0 |  |
| threads | 0 | 0 | - | labels 0 |  |
| transport | 0 | 0 | - | labels 0 |  |
| environment | - | all | - | - | **fails**: `ValueError: <class 'numpy.random._pcg64.PCG64'> is not a known BitGenerator module.` |

### environment: mlserver image (scikit-learn 1.4.1.post1)

`isvc.mlserver.upstream.proba.v2-fp32.null.b32`, adult/lr (5,000 rows; image `mlserver@sha256:b9c6c3e1a4c31ea8714c28fb4d1708de7428f622892b7bb91b5af824c17d603e`; triaged by pod). 

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| format | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| batch | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| threads | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| transport | 4,974 | 0 | 1.6e+09 | fixed 0, cost 0, budget 0 |  |
| environment | 5,000 | 0 | 5.8e+16 | fixed 0, cost 638, budget 142 | **cause** |
| server | 0 | 0 | 0 | fixed 0, cost 638, budget 142 |  |
| deployment | 0 | 0 | 0 | fixed 0, cost 638, budget 142 |  |

### none: within the forest's own thread jitter

`isvc.mlserver.upstream.proba.v2-fp32.null.b32`, adult/rf (5,000 rows; image `mlserver@sha256:b9c6c3e1a4c31ea8714c28fb4d1708de7428f622892b7bb91b5af824c17d603e`; triaged by pod). 

| step | rows changed | rows failed | max ULP | decisions flipped (vs reference) | |
|---|---|---|---|---|---|
| machine | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| format | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| batch | 0 | 0 | 0 | fixed 0, cost 0, budget 0 |  |
| threads | 1 | 0 | 1 | fixed 0, cost 0, budget 0 | noise |
| transport | 1 | 0 | 1 | fixed 0, cost 0, budget 0 | noise |
| environment | 0 | 0 | 0 | fixed 0, cost 0, budget 0 | noise |
| server | 1 | 0 | 1 | fixed 0, cost 0, budget 0 | noise |
| deployment | 2 | 0 | 2 | fixed 0, cost 0, budget 0 | noise |

## 4. Where triage ran

| executor | cpu_image | runs |
|---|---|---|
| docker | Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz | 129 |
| pod | AMD EPYC 7B12 | 92 |

## 5. The text classifiers

Logits walked from the reference (one example per pass, a pair tokenized as a pair, laptop CPU) to what the InferenceService returned. *rows changed* and *max ULP* compare each step with the one before; *label flips* and *rows past rounding* (the four-decimal probabilities) compare with the reference.

**mnli-deberta-xsmall, batch 1** (torch 2.9.1+cpu → 2.10.0+cpu; AMD EPYC 7B12, 4 torch threads in the image)

| step | rows changed | max ULP | max abs | label flips | rows past rounding |
|---|---|---|---|---|---|
| machine | 992 | 4540 | 8.5e-06 | 0 | 2 |
| encoding | 0 | 0 | 0.0e+00 | 0 | 2 |
| batch | 0 | 0 | 0.0e+00 | 0 | 2 |
| environment | 984 | 1486 | 1.2e-05 | 0 | 4 |
| server | 0 | 0 | 0.0e+00 | 0 | 4 |
| deployment | 0 | 0 | 0.0e+00 | 0 | 4 |

**mnli-deberta-xsmall, batch 8** (torch 2.9.1+cpu → 2.10.0+cpu; AMD EPYC 7B12, 4 torch threads in the image)

| step | rows changed | max ULP | max abs | label flips | rows past rounding |
|---|---|---|---|---|---|
| machine | 992 | 4540 | 8.5e-06 | 0 | 2 |
| encoding | 0 | 0 | 0.0e+00 | 0 | 2 |
| batch | 966 | 132 | 3.1e-06 | 0 | 2 |
| environment | 982 | 1536 | 1.2e-05 | 0 | 4 |
| server | 0 | 0 | 0.0e+00 | 0 | 4 |
| deployment | 0 | 0 | 0.0e+00 | 0 | 4 |

**mnli-deberta-xsmall, batch 32** (torch 2.9.1+cpu → 2.10.0+cpu; AMD EPYC 7B12, 4 torch threads in the image)

| step | rows changed | max ULP | max abs | label flips | rows past rounding |
|---|---|---|---|---|---|
| machine | 992 | 4540 | 8.5e-06 | 0 | 2 |
| encoding | 0 | 0 | 0.0e+00 | 0 | 2 |
| batch | 966 | 132 | 3.1e-06 | 0 | 2 |
| environment | 982 | 1536 | 1.2e-05 | 0 | 4 |
| server | 0 | 0 | 0.0e+00 | 0 | 4 |
| deployment | 0 | 0 | 0.0e+00 | 0 | 4 |

**sst2-distilbert, batch 1** (torch 2.9.1+cpu → 2.10.0+cpu; AMD EPYC 7B12, 4 torch threads in the image)

| step | rows changed | max ULP | max abs | label flips | rows past rounding |
|---|---|---|---|---|---|
| machine | 802 | 3836 | 1.3e-05 | 0 | 0 |
| encoding | 0 | 0 | 0.0e+00 | 0 | 0 |
| batch | 0 | 0 | 0.0e+00 | 0 | 0 |
| environment | 749 | 1886 | 1.3e-05 | 0 | 0 |
| server | 0 | 0 | 0.0e+00 | 0 | 0 |
| deployment | 0 | 0 | 0.0e+00 | 0 | 0 |

**sst2-distilbert, batch 8** (torch 2.9.1+cpu → 2.10.0+cpu; AMD EPYC 7B12, 4 torch threads in the image)

| step | rows changed | max ULP | max abs | label flips | rows past rounding |
|---|---|---|---|---|---|
| machine | 802 | 3836 | 1.3e-05 | 0 | 0 |
| encoding | 0 | 0 | 0.0e+00 | 0 | 0 |
| batch | 769 | 1272 | 9.5e-06 | 0 | 0 |
| environment | 733 | 1900 | 1.3e-05 | 0 | 0 |
| server | 0 | 0 | 0.0e+00 | 0 | 0 |
| deployment | 0 | 0 | 0.0e+00 | 0 | 0 |

**sst2-distilbert, batch 32** (torch 2.9.1+cpu → 2.10.0+cpu; AMD EPYC 7B12, 4 torch threads in the image)

| step | rows changed | max ULP | max abs | label flips | rows past rounding |
|---|---|---|---|---|---|
| machine | 802 | 3836 | 1.3e-05 | 0 | 0 |
| encoding | 0 | 0 | 0.0e+00 | 0 | 0 |
| batch | 778 | 1272 | 1.1e-05 | 0 | 1 |
| environment | 735 | 1900 | 1.3e-05 | 0 | 0 |
| server | 0 | 0 | 0.0e+00 | 0 | 0 |
| deployment | 0 | 0 | 0.0e+00 | 0 | 0 |

