# Before an upgrade: the corpus on new serving images

Charmed Kubeflow serves KServe 0.17 today. The charms move to 0.22 next
(canonical/charmed-kubeflow-uats#342: "once the charms ship the 0.22 rocks"), and the rocks will
be rebuilt from KServe 0.22's sources. KServe published v0.22.0-rc1 on 9 December 2026. This
directory is `parity gate image` run on its three tabular servers, 13 December 2026, with the
0.17.0 images as the control:

    parity gate image docker.io/kserve/<server>:v0.22.0-rc1 --out results/upgrade/kserve-v0.22.0-rc1/<server>
    parity gate image docker.io/kserve/<server>:v0.17.0     --out results/upgrade/kserve-v0.17.0/<server>

Each of the 30 corpus models is served from the image the way the kserve-controller charm's
ServingRuntime runs the pod (the charm's arguments, `--nthread=1` for XGBoost and LightGBM,
1 CPU, 2 GiB, a non-root user), with scores requested (`PREDICT_PROBA` for sklearnserver), and
its gate bundle (the whole golden set, 200 to 56,962 rows) replayed over V2 FP64.

## What changes inside the images

| | 0.17.0 | 0.22.0-rc1 |
|---|---|---|
| Python | 3.11.15 | 3.11.18 |
| NumPy | 2.2.4 | 2.4.6 |
| SciPy | 1.15.2 | 1.17.1 |
| OpenBLAS (NumPy's) | 0.3.28 | 0.3.31 |
| scikit-learn (sklearnserver) | 1.5.2 | 1.5.2 |
| scikit-learn (lgbserver) | 1.6.1 | 1.9.1 |
| XGBoost | 2.1.4 | 2.1.4 |
| LightGBM | 4.6.0 | 4.6.0 |
| pandas | 2.2.3 | 2.3.3 |
| orjson | 3.10.16 | 3.12.0 |

The model libraries stay where they are, so every 0.17-era artifact loads. The numerical stack
under them moves: NumPy, SciPy and OpenBLAS. RQ2 found that the BLAS kernel can move a
logistic regression's scores (batch size 1), so this is a change worth checking, not assuming.

## What the gate says

| server | v0.22.0-rc1 | v0.17.0 (control) |
|---|---|---|
| sklearnserver (lr, rf, hgb on six datasets) | 18 of 18 pass | 18 of 18 pass |
| xgbserver | 6 of 6 pass | 6 of 6 pass |
| lgbserver | 6 of 6 pass | 6 of 6 pass |

Every decision is the validated one at every operating point, on every golden row, on both
versions. The scores are bit-identical too, except the random forests, where a few rows move
within the forest's own thread jitter (the RQ1 noise floor), on 0.17.0 as on 0.22.0-rc1. The new
NumPy, SciPy and OpenBLAS change no score these models compute.

Per model: `<version>/<server>/<dataset>__<model>.json` (the gate's full report) and
`summary.md`. When the 0.22 rocks are built, the same command on the rock image is the check
that they serve the corpus as these upstream images do.

## The Charmed Kubeflow 1.11-ubuntu3 candidate

The 1.11-ubuntu3 candidate (announced 4 December 2026) updates the serving images. Its
kserve-controller, `0.17/candidate` revision 1655, deploys three tabular servers, all rebuilt from
commit 9379e1b. None of them is the build the stable revision 1366 deploys (`rock-stable` in
RQ1). Run on 14 December 2026:

    parity gate image docker.io/charmedkubeflow/<server>:<tag> --pull --out results/upgrade/ckf-1.11-ubuntu3-candidate/<server>

| server | image (tag, digest) | gate |
|---|---|---|
| sklearnserver | `0.17.0-9379e1b-20260825092919`, `sha256:f5472af3…` | 18 of 18 pass |
| xgbserver | `0.17.0-9379e1b-20260825092924`, `sha256:d73ffb39…` | 6 of 6 pass |
| lgbserver | `0.17.0-9379e1b-20260825092923`, `sha256:d8ef31f0…` | 6 of 6 pass |

Every decision is the validated one, on every golden row and at every operating point. The scores
are bit-identical apart from the random forests, where up to 4 rows per model move by at most
1.1e-16, within the forest's own thread jitter. Promoting these images changes no decision for
the corpus.
