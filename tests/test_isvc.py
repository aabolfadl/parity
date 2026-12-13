"""The InferenceService path's pure parts: which variants a model gets and what is applied."""

from parity.serving import isvc
from parity.workspace import ModelRecord


def _record(model: str, flavor: str, runtime: str, dataset: str = "credit-g") -> ModelRecord:
    return ModelRecord(
        task="tabular",
        dataset=dataset,
        model=model,
        flavor=flavor,
        runtime=runtime,
        model_uri="models:/m-1",
        model_id="m-1",
        run_id="r",
        artifact_location="file:///tmp/a",
        golden_path="/tmp/g.parquet",
        n_golden=200,
        built_at="2026-12-03T00:00:00+00:00",
    )


def test_sklearn_gets_both_kserve_methods_mlserver_and_mlflow() -> None:
    vs = isvc.variants_for(_record("lr", "sklearn", "sklearnserver"), isvc.VARIANTS)
    assert [v.name for v in vs] == ["p-cg-lr-v1p", "p-cg-lr-v1d", "p-cg-lr-v2", "p-cg-lr-mlf"]
    v1p, v1d, v2, mlf = vs
    assert v1p.env == (("PREDICT_PROBA", "true"),) and v1p.asks == (("proba", ()),)
    assert v1d.env == () and v1d.asks == (("predict", ()),)
    assert v1p.wires == ("v1", "v2-fp64", "v2-fp32")
    assert v2.protocol_version == "v2" and v2.model_format == "sklearn"
    assert v2.asks == (("predict", ()), ("proba", ("predict_proba",)))
    assert v2.wires == ("v2-fp64", "v2-fp32")
    assert (mlf.model_format, mlf.layout) == ("mlflow", "mlflow")


def test_lightgbm_asks_mlserver_for_the_boosters_own_output() -> None:
    vs = isvc.variants_for(
        _record("lgbm", "lightgbm", "lgbserver", "creditcard-fraud"), ["v1", "v2"]
    )
    assert [v.name for v in vs] == ["p-cf-lgbm-v1", "p-cf-lgbm-v2"]
    assert all(v.asks == (("native", ()),) for v in vs)


def test_manifest_is_what_a_user_would_write() -> None:
    v1p = isvc.variants_for(_record("lr", "sklearn", "sklearnserver"), ["v1"])[0]
    m = isvc.manifest(v1p, "kubeflow-user-example-com", "s3://mlflow/parity/credit-g/lr/staged")
    pred = m["spec"]["predictor"]
    assert m["metadata"]["annotations"] == {"sidecar.istio.io/inject": "false"}
    assert pred["serviceAccountName"] == "kserve-controller-s3"
    assert (pred["minReplicas"], pred["maxReplicas"]) == (1, 1)
    model = pred["model"]
    assert model == {
        "modelFormat": {"name": "sklearn"},
        "storageUri": "s3://mlflow/parity/credit-g/lr/staged",
        "env": [{"name": "PREDICT_PROBA", "value": "true"}],
    }
    assert "runtime" not in model and "resources" not in pred  # KServe chooses; runtime limits


def test_names_fit_kubernetes() -> None:
    for model, flavor, rt in (
        ("hgb", "sklearn", "sklearnserver"),
        ("lgbm", "lightgbm", "lgbserver"),
    ):
        for v in isvc.variants_for(
            _record(model, flavor, rt, "give-me-some-credit"), isvc.VARIANTS
        ):
            assert len(v.name) <= 40 and v.name == v.name.lower()
