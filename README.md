# parity

[![CI](https://github.com/aabolfadl/parity/actions/workflows/ci.yaml/badge.svg)](https://github.com/aabolfadl/parity/actions/workflows/ci.yaml)
[![PyPI](https://img.shields.io/pypi/v/serving-parity?label=PyPI)](https://pypi.org/project/serving-parity/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/aabolfadl/parity/blob/main/LICENSE)

**Is the model you serve the model you validated?**

You validate a model in a notebook or pipeline step, then serve it with KServe through a
model-server image and a wire protocol. Library versions, encodings and server defaults can
change what it decides, while every health check stays green. parity is a **fidelity gate**: it
replays a fixed set of validated rows through the deployed endpoint and fails if any **decision**
differs from the validated one, at every threshold you act on.

## Quick start

```bash
pip install "serving-parity[mlflow]"
parity gate bundle golden.parquet --model models:/fraud/3 --threshold cost=0.149 -o bundle/
parity gate check -b bundle/ --url http://fraud.example.com --model-name fraud
```

1. Install. Without the `mlflow` extra, `pip install serving-parity` is enough to check an
   endpoint, or to write a bundle from scores you already have (`--scores <column>`).
2. Where the model was validated: score your golden rows with the model and freeze them, the
   scores and your thresholds into a bundle.
3. Against the deployment: replay the bundle and compare decisions. It exits 1 on any difference.

A deployment that fails the gate, from a real run on Charmed Kubeflow (the server returned labels
instead of probabilities, so every decision at 0.5 was right):

```
Fidelity gate: **FAIL**. 5,000 golden rows, 5,000 answered, 0 refused; 1,233 would not get the validated decision.

| operating point | threshold | decisions flipped | alerts (validated → served) | alert churn | cost, FP + r·FN (validated → served) |
|---|---|---|---|---|---|
| fixed | 0.5 | 0 | 951 → 951 | 0.0% | 2,725 → 2,725 (r = 5) |
| cost | 0.14947 | 1,233 | 2,184 → 951 | 56.5% | 1,558 → 2,725 (r = 5) |
```

## In Kubeflow Pipelines

Each [release](https://github.com/aabolfadl/parity/releases) includes two KFP v2 components:
`fidelity_gate` (returns `passed`, a Markdown report and metrics) and `require_fidelity` (fails
the run). Put promotion after the second one:

```python
from kfp import components

BASE = "https://raw.githubusercontent.com/aabolfadl/parity/v0.1.0/pipelines"
fidelity_gate = components.load_component_from_url(f"{BASE}/fidelity_gate.yaml")
require_fidelity = components.load_component_from_url(f"{BASE}/require_fidelity.yaml")

gate = fidelity_gate(bundle=validate.outputs["bundle"], url=url, model_name="fraud")
promote(...).after(require_fidelity(passed=gate.outputs["passed"], summary=gate.outputs["summary"]))
```

[`gated_deploy.yaml`](https://github.com/aabolfadl/parity/blob/main/pipelines/gated_deploy.yaml)
is a complete train → deploy → gate → promote pipeline for Charmed Kubeflow.

## What it finds

On Charmed Kubeflow 1.11 (KServe 0.17), across 32 models and 12.9 million replayed predictions:

- **Server defaults:** the scikit-learn server returns labels unless `PREDICT_PROBA=true`. Up to
  56% of the decisions at a tuned threshold change, and almost none at 0.5.
- **Protocol choice:** declaring `protocolVersion: v2` switches to MLServer 1.5.0 with an older
  scikit-learn. Every logistic-regression probability is wrong and HistGradientBoosting fails to
  load ([kserve-operators#879](https://github.com/canonical/kserve-operators/issues/879)).
- **Encoding:** a V1 JSON `null` reaches the model as `None` and skips its imputer
  ([kserve#6874](https://github.com/kserve/kserve/issues/6874)).
- **The usual checks miss most of this.** A smoke test caught 16% of the faults that changed a
  decision, and schema validation 82%. Mean-absolute-error checks missed 1% to 16%, depending on
  the tolerance.

## Learn more

- [The guide](https://github.com/aabolfadl/parity/blob/main/docs/guide.md): every option, the
  Python API, KFP, the usual causes of a failing gate, choosing a golden set, and reproducing the
  study.
- [Design](https://github.com/aabolfadl/parity/blob/main/docs/design.md) and
  [corpus](https://github.com/aabolfadl/parity/blob/main/docs/corpus.md): the method and the 32
  models.
- [Results](https://github.com/aabolfadl/parity/tree/main/results) and the
  [paper](https://github.com/aabolfadl/parity/tree/main/paper).
- [Changelog](https://github.com/aabolfadl/parity/blob/main/CHANGELOG.md).

If you use parity in research, please cite it
([CITATION.cff](https://github.com/aabolfadl/parity/blob/main/CITATION.cff)).

## License

Apache-2.0. Datasets and models used by the study are fetched from OpenML and Hugging Face under
their own licences; this repository redistributes no rows.
