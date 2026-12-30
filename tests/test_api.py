"""Focused API and inference pipeline tests for FraudShield AI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from fraudshield.api import (
    EXPECTED_FEATURE_NAMES,
    create_app,
    load_inference_artifacts,
)


class _StubModel:
    """Lightweight picklable binary classifier stub for API tests."""

    def __init__(
        self,
        proba_pair: tuple[float, float] = (0.80, 0.20),
        classes: list[int] | None = None,
        raise_on_predict: bool = False,
    ) -> None:
        self.proba_pair = proba_pair
        self.classes_ = np.array(classes if classes is not None else [0, 1])
        self.raise_on_predict = raise_on_predict
        self.call_count = 0
        self.last_columns: list[str] | None = None
        self.last_values: np.ndarray | None = None

    def fit(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("Model.fit() must never be called by the inference API!")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        self.call_count += 1
        self.last_columns = list(X.columns)
        self.last_values = X.to_numpy().copy()
        if self.raise_on_predict:
            raise RuntimeError("Simulated internal model failure at C:/secret/path")
        return np.tile(np.array(self.proba_pair, dtype=float), (len(X), 1))


class _StubScaler:
    """Minimal picklable transformer stub to verify scaled bundle handling."""

    def __init__(self, offset: float = 100.0) -> None:
        self.offset = offset

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.to_numpy(dtype=float) + self.offset


class _NoPredictProbaModel:
    classes_ = np.array([0, 1])


def _valid_payload() -> dict[str, float]:
    """Return a valid 30-feature transaction dictionary."""
    payload: dict[str, float] = {"Time": 100.0}
    for i in range(1, 29):
        payload[f"V{i}"] = 0.1 * i
    payload["Amount"] = 49.95
    return payload


def _write_artifacts(
    base_dir: Path,
    model: object | None = None,
    feature_type: str = "unscaled",
    scaler: object | None = None,
    feature_names: list[str] | None = None,
    threshold: float | object = 0.25,
    model_name: str = "random_forest",
) -> tuple[Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    model_path = base_dir / "provisional_model.joblib"
    thresh_path = base_dir / "threshold_metadata.json"

    bundle = {
        "model_name": model_name,
        "feature_type": feature_type,
        "model": model if model is not None else _StubModel(),
        "scaler": scaler,
        "feature_names": feature_names
        if feature_names is not None
        else list(EXPECTED_FEATURE_NAMES),
    }
    joblib.dump(bundle, model_path)
    thresh_path.write_text(
        json.dumps({"selected_threshold": threshold}), encoding="utf-8"
    )
    return model_path, thresh_path


def test_app_startup_root_and_health_ready(tmp_path: Path) -> None:
    """Application loads valid artifacts once at startup and reports ready."""
    model_path, thresh_path = _write_artifacts(tmp_path)
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        root_data = root_resp.json()
        assert root_data["application"] == "FraudShield AI"
        assert root_data["status"] == "running"
        assert isinstance(root_data["version"], str) and root_data["version"]

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {
            "status": "ready",
            "model_loaded": True,
            "model_name": "random_forest",
            "threshold_available": True,
        }


def test_missing_model_artifact_handled_cleanly(tmp_path: Path) -> None:
    """Missing model file fails loader validation and causes /health and /predict to return 503."""
    missing_model = tmp_path / "missing.joblib"
    thresh_path = tmp_path / "threshold_metadata.json"
    thresh_path.write_text(json.dumps({"selected_threshold": 0.25}), encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        load_inference_artifacts(missing_model, thresh_path)

    app = create_app(model_path=missing_model, threshold_metadata_path=thresh_path)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False
        assert health.json()["threshold_available"] is False

        pred = client.post("/predict", json=_valid_payload())
        assert pred.status_code == 503


@pytest.mark.parametrize(
    "threshold_content",
    [
        None,  # Missing file
        "{invalid-json",
        json.dumps({"other_key": 0.25}),
        json.dumps({"selected_threshold": 1.5}),
        json.dumps({"selected_threshold": -0.1}),
        json.dumps({"selected_threshold": True}),
    ],
)
def test_invalid_or_missing_threshold_metadata_rejected(
    tmp_path: Path, threshold_content: str | None
) -> None:
    """Missing, malformed, or out-of-range threshold metadata is rejected."""
    model_path, thresh_path = _write_artifacts(tmp_path)
    if threshold_content is None:
        thresh_path.unlink()
    else:
        thresh_path.write_text(threshold_content, encoding="utf-8")

    with pytest.raises((FileNotFoundError, ValueError)):
        load_inference_artifacts(model_path, thresh_path)

    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False


def test_invalid_model_bundle_rejected(tmp_path: Path) -> None:
    """Corrupted bundles, missing predict_proba, missing class 1, or wrong features fail cleanly."""
    thresh_path = tmp_path / "threshold_metadata.json"
    thresh_path.write_text(json.dumps({"selected_threshold": 0.25}), encoding="utf-8")

    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_text("not-a-joblib-file", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or corrupted"):
        load_inference_artifacts(corrupt_path, thresh_path)

    no_proba_path, _ = _write_artifacts(
        tmp_path / "no_proba", model=_NoPredictProbaModel()
    )
    with pytest.raises(ValueError, match="predict_proba"):
        load_inference_artifacts(no_proba_path, thresh_path)

    only_zero_path, _ = _write_artifacts(
        tmp_path / "only_zero", model=_StubModel(proba_pair=(1.0, 0.0), classes=[0, 2])
    )
    with pytest.raises(ValueError, match="Positive fraud class 1 missing"):
        load_inference_artifacts(only_zero_path, thresh_path)

    wrong_feats_path, _ = _write_artifacts(
        tmp_path / "wrong_feats", feature_names=["Time", "V1", "Amount"]
    )
    with pytest.raises(ValueError, match="Expected 30 unique features"):
        load_inference_artifacts(wrong_feats_path, thresh_path)


def test_input_validation_rejects_bad_payloads(tmp_path: Path) -> None:
    """Input schema rejects missing/extra/Class fields, strings, bools, NaN, Inf, and negatives."""
    model_path, thresh_path = _write_artifacts(tmp_path)
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)

    with TestClient(app) as client:
        # Missing feature
        missing_payload = _valid_payload()
        del missing_payload["V14"]
        assert client.post("/predict", json=missing_payload).status_code == 422

        # Extra feature and forbidden Class target
        extra_payload = _valid_payload()
        extra_payload["extra_feature"] = 1.0
        assert client.post("/predict", json=extra_payload).status_code == 422

        class_payload = _valid_payload()
        class_payload["Class"] = 1
        assert client.post("/predict", json=class_payload).status_code == 422

        # String and boolean coercion blocked
        str_payload = _valid_payload()
        str_payload["V1"] = "not-a-number"  # type: ignore[assignment]
        assert client.post("/predict", json=str_payload).status_code == 422

        numeric_str_payload = _valid_payload()
        numeric_str_payload["V1"] = "1.25"  # type: ignore[assignment]
        assert client.post("/predict", json=numeric_str_payload).status_code == 422

        bool_payload = _valid_payload()
        bool_payload["V1"] = True  # type: ignore[assignment]
        assert client.post("/predict", json=bool_payload).status_code == 422

        # NaN, +Inf, -Inf rejected
        for non_finite in ("NaN", "Infinity", "-Infinity"):
            raw_json = json.dumps(_valid_payload()).replace(
                '"V1": 0.1', f'"V1": {non_finite}', 1
            )
            resp = client.post(
                "/predict",
                content=raw_json,
                headers={"Content-Type": "application/json"},
            )
            assert resp.status_code == 422

        # Negative Time and negative Amount rejected
        neg_time = _valid_payload()
        neg_time["Time"] = -0.1
        assert client.post("/predict", json=neg_time).status_code == 422

        neg_amount = _valid_payload()
        neg_amount["Amount"] = -1.0
        assert client.post("/predict", json=neg_amount).status_code == 422


def test_prediction_class1_lookup_feature_order_and_single_call(tmp_path: Path) -> None:
    """Class 1 probability uses model.classes_, respects bundle feature order, and calls predict_proba once."""
    reversed_order = list(reversed(EXPECTED_FEATURE_NAMES))
    # Place class 1 at column index 0 to prove we look up model.classes_ rather than assuming index 1.
    stub = _StubModel(proba_pair=(0.73, 0.27), classes=[1, 0])
    model_path, thresh_path = _write_artifacts(
        tmp_path,
        model=stub,
        feature_names=reversed_order,
        threshold=0.25,
    )
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 200
        body = resp.json()
        assert body["fraud_probability"] == pytest.approx(0.73)
        assert body["threshold"] == pytest.approx(0.25)
        assert body["prediction"] == "FRAUD"
        assert body["model_name"] == "random_forest"

        loaded_model = app.state.artifacts.bundle["model"]
        assert loaded_model.call_count == 1
        assert loaded_model.last_columns == reversed_order
        assert "Class" not in loaded_model.last_columns


@pytest.mark.parametrize(
    ("prob_1", "expected_label"),
    [
        (0.2499, "LEGITIMATE"),
        (0.25, "FRAUD"),
        (0.82, "FRAUD"),
    ],
)
def test_threshold_decision_boundary(
    tmp_path: Path, prob_1: float, expected_label: str
) -> None:
    """Decision uses inclusive >= comparison against the loaded threshold."""
    stub = _StubModel(proba_pair=(1.0 - prob_1, prob_1), classes=[0, 1])
    model_path, thresh_path = _write_artifacts(tmp_path, model=stub, threshold=0.25)
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 200
        data = resp.json()
        assert data["fraud_probability"] == pytest.approx(prob_1)
        assert data["prediction"] == expected_label


@pytest.mark.parametrize(
    "bad_pair",
    [
        (0.5, float("nan")),
        (0.5, float("inf")),
        (1.2, -0.2),
        (-0.1, 1.1),
    ],
)
def test_invalid_model_probability_returns_safe_500(
    tmp_path: Path, bad_pair: tuple[float, float]
) -> None:
    """Out-of-range or non-finite model probabilities return HTTP 500 without leaking internals."""
    stub = _StubModel(proba_pair=bad_pair, classes=[0, 1])
    model_path, thresh_path = _write_artifacts(tmp_path, model=stub)
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 500
        assert resp.json() == {
            "detail": "Prediction failed due to an internal inference error."
        }


def test_model_inference_exception_returns_safe_500(tmp_path: Path) -> None:
    """Exceptions inside predict_proba return HTTP 500 without exposing stack traces or paths."""
    stub = _StubModel(raise_on_predict=True)
    model_path, thresh_path = _write_artifacts(tmp_path, model=stub)
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 500
        detail = resp.json()["detail"]
        assert "secret/path" not in detail
        assert "RuntimeError" not in detail


def test_scaled_bundle_applies_stored_scaler_without_refitting(tmp_path: Path) -> None:
    """When a scaled bundle is provided, its stored scaler transforms inputs before predict_proba."""
    stub = _StubModel(proba_pair=(0.70, 0.30))
    scaler = _StubScaler(offset=100.0)
    model_path, thresh_path = _write_artifacts(
        tmp_path,
        model=stub,
        feature_type="scaled",
        scaler=scaler,
    )
    app = create_app(model_path=model_path, threshold_metadata_path=thresh_path)
    payload = _valid_payload()

    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200

        loaded_model = app.state.artifacts.bundle["model"]
        assert loaded_model.last_values is not None
        assert loaded_model.last_values[0, 0] == pytest.approx(payload["Time"] + 100.0)


def test_env_var_configures_artifacts_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FRAUDSHIELD_ARTIFACTS_DIR configures startup artifact loading without CWD dependence."""
    custom_dir = tmp_path / "custom_artifacts"
    _write_artifacts(custom_dir, threshold=0.33)
    monkeypatch.setenv("FRAUDSHIELD_ARTIFACTS_DIR", str(custom_dir))

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        resp = client.post("/predict", json=_valid_payload())
        assert resp.status_code == 200
        assert resp.json()["threshold"] == pytest.approx(0.33)


def test_real_approved_artifacts_unscaled_and_no_test_dataset_access() -> None:
    """Real Phase 4/5 artifacts load as unscaled Random Forest (threshold 0.25) without touching data."""
    real_model = Path("artifacts/provisional_model.joblib")
    real_thresh = Path("artifacts/threshold_metadata.json")
    if not (real_model.exists() and real_thresh.exists()):
        pytest.skip("Approved Phase 4/5 artifacts not present on disk.")

    with (
        patch(
            "fraudshield.data_preprocessing.prepare_datasets",
            side_effect=AssertionError(
                "Test/training dataset must never be loaded by API!"
            ),
        ),
        patch(
            "pandas.read_csv",
            side_effect=AssertionError("CSV datasets must never be read by API!"),
        ),
    ):
        app = create_app(model_path=real_model, threshold_metadata_path=real_thresh)
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["model_name"] == "random_forest"

            artifacts = app.state.artifacts
            assert artifacts.feature_type == "unscaled"
            assert artifacts.bundle["scaler"] is None
            assert artifacts.threshold == pytest.approx(0.25)

            resp = client.post("/predict", json=_valid_payload())
            assert resp.status_code == 200
            body = resp.json()
            assert 0.0 <= body["fraud_probability"] <= 1.0
            assert body["threshold"] == pytest.approx(0.25)
            assert body["prediction"] in {"FRAUD", "LEGITIMATE"}
            assert body["model_name"] == "random_forest"


def test_metrics_endpoint_prometheus_format_and_no_self_recursion(
    tmp_path: Path,
) -> None:
    """GET /metrics returns Prometheus exposition format and does not instrument itself."""
    model_path, thresh_path = _write_artifacts(tmp_path)
    registry = CollectorRegistry()
    app = create_app(
        model_path=model_path,
        threshold_metadata_path=thresh_path,
        registry=registry,
    )

    with TestClient(app) as client:
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "text/plain" in metrics_resp.headers["content-type"]
        text = metrics_resp.text
        assert "# TYPE http_requests_total counter" in text
        assert "# TYPE http_request_duration_seconds histogram" in text
        assert "# TYPE fraudshield_predictions_total counter" in text
        assert "# TYPE fraudshield_prediction_probability histogram" in text

        # Call /metrics again and verify /metrics is never recorded in http_requests_total.
        client.get("/metrics")
        assert (
            registry.get_sample_value(
                "http_requests_total",
                {"method": "GET", "endpoint": "/metrics", "status_code": "200"},
            )
            is None
        )


def test_metrics_http_counters_latency_and_predictions_recorded_accurately(
    tmp_path: Path,
) -> None:
    """HTTP status counters, latency histograms, prediction counters, and probabilities track accurately."""
    fraud_stub = _StubModel(proba_pair=(0.18, 0.82), classes=[0, 1])
    model_path, thresh_path = _write_artifacts(
        tmp_path, model=fraud_stub, threshold=0.25
    )
    registry = CollectorRegistry()
    app = create_app(
        model_path=model_path,
        threshold_metadata_path=thresh_path,
        registry=registry,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        fraud_resp = client.post("/predict", json=_valid_payload())
        assert fraud_resp.status_code == 200
        assert fraud_resp.json()["prediction"] == "FRAUD"

        # Swap model output to legitimate on the loaded stub and score again.
        app.state.artifacts.bundle["model"].proba_pair = (0.90, 0.10)
        legit_resp = client.post("/predict", json=_valid_payload())
        assert legit_resp.status_code == 200
        assert legit_resp.json()["prediction"] == "LEGITIMATE"

        # Unmatched route normalizes endpoint label to 'unmatched'.
        assert client.get("/does-not-exist-123").status_code == 404

        metrics_text = client.get("/metrics").text

    assert (
        registry.get_sample_value(
            "http_requests_total",
            {"method": "GET", "endpoint": "/health", "status_code": "200"},
        )
        == 1.0
    )
    assert (
        registry.get_sample_value(
            "http_requests_total",
            {"method": "POST", "endpoint": "/predict", "status_code": "200"},
        )
        == 2.0
    )
    assert (
        registry.get_sample_value(
            "http_requests_total",
            {"method": "GET", "endpoint": "unmatched", "status_code": "404"},
        )
        == 1.0
    )
    assert (
        registry.get_sample_value(
            "http_request_duration_seconds_count",
            {"method": "POST", "endpoint": "/predict"},
        )
        == 2.0
    )
    assert (
        registry.get_sample_value(
            "fraudshield_predictions_total", {"prediction": "FRAUD"}
        )
        == 1.0
    )
    assert (
        registry.get_sample_value(
            "fraudshield_predictions_total", {"prediction": "LEGITIMATE"}
        )
        == 1.0
    )
    assert registry.get_sample_value("fraudshield_prediction_probability_count") == 2.0
    assert registry.get_sample_value(
        "fraudshield_prediction_probability_sum"
    ) == pytest.approx(0.92)
    # Ensure no raw transaction values appear in Prometheus exposition output.
    assert "49.95" not in metrics_text
    assert "/does-not-exist-123" not in metrics_text


def test_metrics_do_not_increment_prediction_counters_on_errors(
    tmp_path: Path,
) -> None:
    """Validation (422) and inference (500) errors increment HTTP status counters, not predictions."""
    exploding = _StubModel(raise_on_predict=True)
    model_path, thresh_path = _write_artifacts(tmp_path, model=exploding)
    registry = CollectorRegistry()
    app = create_app(
        model_path=model_path,
        threshold_metadata_path=thresh_path,
        registry=registry,
    )

    with TestClient(app) as client:
        bad_payload = _valid_payload()
        bad_payload["Amount"] = -5.0
        assert client.post("/predict", json=bad_payload).status_code == 422
        assert client.post("/predict", json=_valid_payload()).status_code == 500

    assert (
        registry.get_sample_value(
            "http_requests_total",
            {"method": "POST", "endpoint": "/predict", "status_code": "422"},
        )
        == 1.0
    )
    assert (
        registry.get_sample_value(
            "http_requests_total",
            {"method": "POST", "endpoint": "/predict", "status_code": "500"},
        )
        == 1.0
    )
    assert (
        registry.get_sample_value(
            "fraudshield_predictions_total", {"prediction": "FRAUD"}
        )
        == 0.0
    )
    assert (
        registry.get_sample_value(
            "fraudshield_predictions_total", {"prediction": "LEGITIMATE"}
        )
        == 0.0
    )
    assert registry.get_sample_value("fraudshield_prediction_probability_count") == 0.0


def test_api_import_does_not_load_xgboost() -> None:
    """Importing fraudshield.api in a fresh interpreter must not import xgboost."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path("src").resolve())
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, fraudshield.api; assert 'xgboost' not in sys.modules",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_monitoring_configs_match_api_metrics() -> None:
    """Prometheus config and Grafana dashboard reference valid API metric names."""
    prom_path = Path("prometheus.yml")
    dash_path = Path("grafana/dashboards/fraudshield_overview.json")
    assert prom_path.exists() and dash_path.exists()

    prom_text = prom_path.read_text(encoding="utf-8")
    assert "fraudshield-api" in prom_text
    assert "/metrics" in prom_text

    dashboard = json.loads(dash_path.read_text(encoding="utf-8"))
    exprs = " ".join(
        target.get("expr", "")
        for panel in dashboard.get("panels", [])
        for target in panel.get("targets", [])
    )
    for metric_name in (
        "http_requests_total",
        "http_request_duration_seconds",
        "fraudshield_predictions_total",
        "fraudshield_prediction_probability",
    ):
        assert metric_name in exprs
