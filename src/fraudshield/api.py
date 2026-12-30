"""FastAPI inference service for FraudShield AI."""

from __future__ import annotations

import json
import math
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fraudshield import __version__
from fraudshield.data_validation import EXPECTED_COLUMNS, TARGET_COLUMN
from fraudshield.model_training import DEFAULT_ARTIFACTS_DIR
from fraudshield.threshold_optimization import (
    DEFAULT_PROVISIONAL_MODEL_PATH,
    DEFAULT_THRESHOLD_METADATA_FILENAME,
    load_provisional_model_bundle,
    predict_positive_probabilities,
)

DEFAULT_THRESHOLD_METADATA_PATH = (
    DEFAULT_ARTIFACTS_DIR / DEFAULT_THRESHOLD_METADATA_FILENAME
)
ARTIFACTS_DIR_ENV_VAR = "FRAUDSHIELD_ARTIFACTS_DIR"
EXPECTED_FEATURE_NAMES: tuple[str, ...] = tuple(
    col for col in EXPECTED_COLUMNS if col != TARGET_COLUMN
)


def resolve_artifacts_dir() -> Path:
    """Resolve artifact directory from environment variable or project-relative fallback."""
    env_dir = os.getenv(ARTIFACTS_DIR_ENV_VAR)
    if env_dir:
        return Path(env_dir)
    if DEFAULT_ARTIFACTS_DIR.exists():
        return DEFAULT_ARTIFACTS_DIR
    return Path(__file__).resolve().parents[2] / "artifacts"


@dataclass(frozen=True)
class InferenceArtifacts:
    """Validated model bundle and decision threshold loaded once at startup."""

    bundle: dict[str, Any]
    model_name: str
    feature_type: str
    feature_names: tuple[str, ...]
    threshold: float


@dataclass(frozen=True)
class ApiMetrics:
    """Prometheus metrics container bound to an isolated CollectorRegistry."""

    registry: CollectorRegistry
    http_requests_total: Counter
    http_request_duration_seconds: Histogram
    predictions_total: Counter
    prediction_probability: Histogram


def build_api_metrics(registry: CollectorRegistry | None = None) -> ApiMetrics:
    """Register FraudShield API operational and prediction metrics on a registry."""
    metrics_registry = registry if registry is not None else CollectorRegistry()
    http_requests_total = Counter(
        "http_requests_total",
        "Total HTTP requests processed by the FraudShield API.",
        labelnames=("method", "endpoint", "status_code"),
        registry=metrics_registry,
    )
    http_request_duration_seconds = Histogram(
        "http_request_duration_seconds",
        "HTTP request processing duration in seconds.",
        labelnames=("method", "endpoint"),
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
        registry=metrics_registry,
    )
    predictions_total = Counter(
        "fraudshield_predictions_total",
        "Total successful fraud classification predictions.",
        labelnames=("prediction",),
        registry=metrics_registry,
    )
    predictions_total.labels(prediction="FRAUD")
    predictions_total.labels(prediction="LEGITIMATE")

    prediction_probability = Histogram(
        "fraudshield_prediction_probability",
        "Distribution of predicted fraud probabilities for successful predictions.",
        buckets=(0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0),
        registry=metrics_registry,
    )
    return ApiMetrics(
        registry=metrics_registry,
        http_requests_total=http_requests_total,
        http_request_duration_seconds=http_request_duration_seconds,
        predictions_total=predictions_total,
        prediction_probability=prediction_probability,
    )


class TransactionRequest(BaseModel):
    """Strict 30-feature transaction payload matching credit card model inputs."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Time: float = Field(
        ge=0.0, description="Elapsed seconds since first transaction (>= 0)."
    )
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(ge=0.0, description="Transaction amount (>= 0).")

    @field_validator("*", mode="before")
    @classmethod
    def _validate_strict_finite_number(cls, value: Any) -> float:
        """Accept only finite int/float JSON numbers; reject strings, booleans, and non-finite values."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "Value must be a finite number (strings and booleans are not accepted)."
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(
                "Value must be finite (NaN and Infinity are not accepted)."
            )
        return numeric


class PredictionResponse(BaseModel):
    """Inference output containing fraud probability, active threshold, decision, and model name."""

    fraud_probability: float
    threshold: float
    prediction: Literal["FRAUD", "LEGITIMATE"]
    model_name: str


class HealthResponse(BaseModel):
    """Readiness payload for service and artifact loading status."""

    status: Literal["ready", "not_ready"]
    model_loaded: bool
    model_name: str | None
    threshold_available: bool


class RootResponse(BaseModel):
    """Basic API metadata."""

    application: str
    status: str
    version: str


def load_inference_artifacts(
    model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
    threshold_metadata_path: str | Path = DEFAULT_THRESHOLD_METADATA_PATH,
) -> InferenceArtifacts:
    """Load and validate model bundle and threshold metadata for inference."""
    try:
        bundle = load_provisional_model_bundle(model_path=model_path)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted model bundle: {exc}") from exc

    model = bundle["model"]
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError(
            "Loaded model does not provide a callable predict_proba() method."
        )
    if not hasattr(model, "classes_"):
        raise ValueError("Loaded model does not expose classes_ attribute.")

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(
            f"Positive fraud class 1 missing from model.classes_: {classes}"
        )

    feature_names = tuple(bundle["feature_names"])
    if len(feature_names) != len(EXPECTED_FEATURE_NAMES) or len(
        set(feature_names)
    ) != len(EXPECTED_FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(EXPECTED_FEATURE_NAMES)} unique features; got {len(feature_names)}."
        )
    if set(feature_names) != set(EXPECTED_FEATURE_NAMES):
        raise ValueError(
            "Model feature_names do not match expected 30 transaction features."
        )

    feature_type = str(bundle["feature_type"])
    if feature_type == "scaled":
        scaler = bundle.get("scaler")
        if scaler is None or not callable(getattr(scaler, "transform", None)):
            raise ValueError("Scaled model bundle is missing a valid transformer.")

    meta_path = Path(threshold_metadata_path)
    if not meta_path.exists():
        raise FileNotFoundError(f"Threshold metadata file not found: {meta_path}")

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse threshold metadata JSON: {exc}") from exc

    if not isinstance(meta, dict) or "selected_threshold" not in meta:
        raise ValueError("Threshold metadata JSON is missing 'selected_threshold'.")

    raw_threshold = meta["selected_threshold"]
    if isinstance(raw_threshold, bool) or not isinstance(raw_threshold, (int, float)):
        raise ValueError("selected_threshold must be a finite numeric value.")
    threshold = float(raw_threshold)
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError(
            f"selected_threshold must lie within [0.0, 1.0]; got {threshold}."
        )

    return InferenceArtifacts(
        bundle=bundle,
        model_name=str(bundle["model_name"]),
        feature_type=feature_type,
        feature_names=feature_names,
        threshold=threshold,
    )


def score_transaction(
    artifacts: InferenceArtifacts,
    transaction: TransactionRequest,
) -> PredictionResponse:
    """Run single-transaction prediction and apply inclusive threshold decision."""
    payload = transaction.model_dump()
    features_df = pd.DataFrame([payload], columns=list(artifacts.feature_names))
    proba_arr = predict_positive_probabilities(artifacts.bundle, features_df)
    fraud_probability = float(proba_arr[0])

    decision: Literal["FRAUD", "LEGITIMATE"] = (
        "FRAUD" if fraud_probability >= artifacts.threshold else "LEGITIMATE"
    )
    return PredictionResponse(
        fraud_probability=fraud_probability,
        threshold=artifacts.threshold,
        prediction=decision,
        model_name=artifacts.model_name,
    )


def create_app(
    model_path: str | Path | None = None,
    threshold_metadata_path: str | Path | None = None,
    registry: CollectorRegistry | None = None,
) -> FastAPI:
    """Create the FastAPI inference application with startup artifact loading."""
    metrics = build_api_metrics(registry=registry)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        artifacts_dir = resolve_artifacts_dir()
        resolved_model_path = (
            Path(model_path)
            if model_path is not None
            else artifacts_dir / "provisional_model.joblib"
        )
        resolved_threshold_path = (
            Path(threshold_metadata_path)
            if threshold_metadata_path is not None
            else artifacts_dir / DEFAULT_THRESHOLD_METADATA_FILENAME
        )
        try:
            application.state.artifacts = load_inference_artifacts(
                model_path=resolved_model_path,
                threshold_metadata_path=resolved_threshold_path,
            )
            application.state.load_failed = False
        except Exception:
            application.state.artifacts = None
            application.state.load_failed = True
        yield

    application = FastAPI(
        title="FraudShield AI Inference API",
        version=__version__,
        description="Credit-card fraud probability scoring and threshold decision API.",
        lifespan=lifespan,
    )
    application.state.metrics = metrics

    @application.middleware("http")
    async def prometheus_http_middleware(request: Request, call_next: Any) -> Response:
        # Exclude /metrics from self-instrumentation.
        if request.url.path == "/metrics":
            return await call_next(request)

        start = time.perf_counter()
        status_code = "500"
        try:
            response = await call_next(request)
            status_code = str(response.status_code)
            return response
        finally:
            elapsed = time.perf_counter() - start
            route = request.scope.get("route")
            endpoint = (
                route.path
                if route is not None and hasattr(route, "path")
                else "unmatched"
            )
            metrics.http_request_duration_seconds.labels(
                method=request.method,
                endpoint=endpoint,
            ).observe(elapsed)
            metrics.http_requests_total.labels(
                method=request.method,
                endpoint=endpoint,
                status_code=status_code,
            ).inc()

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Strip raw input values so NaN/Inf inputs never break JSON error serialization.
        sanitized = [
            {"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")}
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": sanitized})

    @application.get("/", response_model=RootResponse)
    def root() -> RootResponse:
        return RootResponse(
            application="FraudShield AI",
            status="running",
            version=__version__,
        )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse | JSONResponse:
        artifacts: InferenceArtifacts | None = getattr(
            request.app.state, "artifacts", None
        )
        if artifacts is None:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=HealthResponse(
                    status="not_ready",
                    model_loaded=False,
                    model_name=None,
                    threshold_available=False,
                ).model_dump(),
            )
        return HealthResponse(
            status="ready",
            model_loaded=True,
            model_name=artifacts.model_name,
            threshold_available=True,
        )

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        request: Request, transaction: TransactionRequest
    ) -> PredictionResponse:
        artifacts: InferenceArtifacts | None = getattr(
            request.app.state, "artifacts", None
        )
        if artifacts is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference service is not ready; model artifacts failed to load.",
            )

        try:
            result = score_transaction(artifacts, transaction)
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Prediction failed due to an internal inference error.",
            ) from exc

        metrics.predictions_total.labels(prediction=result.prediction).inc()
        metrics.prediction_probability.observe(result.fraud_probability)
        return result

    @application.get("/metrics")
    def get_metrics() -> Response:
        return Response(
            content=generate_latest(metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    return application


app = create_app()
