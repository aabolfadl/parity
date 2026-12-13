# Changelog

All notable changes to parity are listed here. Versions follow [Semantic Versioning](https://semver.org/);
before 1.0, a minor version may change the bundle format or the command line.

## 0.1.0 (2026-12-14)

The first release.

### The fidelity gate

- `parity gate bundle`: write a gate bundle (golden rows, validated scores, frozen thresholds)
  from a table, scoring it with an MLflow model (`--model`, needs the `mlflow` extra) or taking the
  scores from a column (`--scores`).
- `parity gate check`: replay a bundle through a KServe V1 or V2 endpoint and compare decisions at
  every operating point. Exits 1 if any decision differs or any row is refused; writes JSON and
  Markdown reports.
- Python API in `parity.gate`: `Bundle`, `bundle_from_table`, `write_bundle`, `load_bundle`,
  `log_bundle` (to MLflow), `check`, `evaluate`, `Tolerance`.
- Kubeflow Pipelines v2 components: `pipelines/fidelity_gate.yaml` (always succeeds, returns
  `passed`, a Markdown report and metrics) and `pipelines/require_fidelity.yaml` (fails the run when
  the gate did not pass), plus `pipelines/gated_deploy.yaml`, a complete train → validate → deploy →
  gate → promote example for Charmed Kubeflow.
- Bundle format version 1: `golden.parquet`, `reference.parquet`, `fidelity.json`.

### The study

- A 32-model corpus (six tabular datasets × five model families, two transformer classifiers),
  pinned by hash in `corpus/corpus.lock.json`.
- Commands to rebuild it and replay it through KServe's model servers: `corpus build`, `reference`,
  `serve`, `isvc`, `compare`, `triage`, `repro`, `consequence`, `faults`, `gate image`.
- Results for Charmed Kubeflow 1.11 (KServe 0.17) and KServe v0.22.0-rc1 under `results/`, and the
  paper's source under `paper/`.
