"""Unit tests for local MLflow experiment tracking."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import joblib
import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient

from fraudshield.experiment_tracking import (
    build_phase4_run_records,
    build_phase5_run_record,
    ensure_experiment,
    get_tracking_uri,
    log_tracked_run,
    sanitize_metrics,
    track_all_experiments,
)


@pytest.fixture(autouse=True)
def _isolate_mlflow_tracking(tmp_path: Path):
    """Ensure MLflow global tracking URI stays isolated in a temporary directory."""
    isolated_uri = (tmp_path / "_isolated_mlruns").as_uri()
    mlflow.set_tracking_uri(isolated_uri)
    yield
    if mlflow.active_run() is not None:
        mlflow.end_run()
    mlflow.set_tracking_uri(isolated_uri)


def _write_sample_artifacts(base_dir: Path) -> tuple[Path, Path, Path]:
    """Create minimal synthetic model and metadata artifacts in tmp_path."""
    base_dir.mkdir(parents=True, exist_ok=True)
    model_path = base_dir / "provisional_model.joblib"
    provisional_meta_path = base_dir / "provisional_model_metadata.json"
    threshold_meta_path = base_dir / "threshold_metadata.json"

    joblib.dump({"model_name": "random_forest", "feature_type": "unscaled"}, model_path)

    provisional_meta_path.write_text(
        json.dumps(
            {
                "model_name": "random_forest",
                "feature_type": "unscaled",
                "selection_metric": "validation_pr_auc",
                "temporary_threshold": 0.5,
                "feature_names": ["Time", "V1", "Amount"],
                "params": {
                    "n_estimators": 100,
                    "max_depth": 12,
                    "min_samples_leaf": 5,
                    "class_weight": "balanced",
                    "random_state": 42,
                },
                "validation_metrics": {
                    "roc_auc": 0.9725,
                    "pr_auc": 0.8714,
                    "precision": 1.0,
                    "recall": 0.75,
                    "f1": 0.8571,
                    "training_time_seconds": 12.34,
                },
                "test_set_evaluated": False,
            }
        ),
        encoding="utf-8",
    )

    threshold_meta_path.write_text(
        json.dumps(
            {
                "model_name": "random_forest",
                "feature_type": "unscaled",
                "selection_criterion": "minimum_validation_total_cost",
                "tie_breaking_rule": "Minimum (total_cost, false_negatives)",
                "default_threshold": 0.5,
                "selected_threshold": 0.25,
                "cost_assumptions": {
                    "fp_cost_unit": 1.0,
                    "fn_cost_unit": 10.0,
                    "cost_units": "normalized_hypothetical_units",
                    "is_hypothetical": True,
                },
                "validation_metrics_at_selected_threshold": {
                    "precision": 0.9038,
                    "recall": 0.8393,
                    "f1": 0.8704,
                    "fp": 5,
                    "fn": 9,
                    "tp": 47,
                    "tn": 42661,
                    "total_cost": 95.0,
                    "avg_cost_per_transaction": 0.002224,
                },
                "cost_comparison": {
                    "default_total_cost": 140.0,
                    "cost_reduction_units": 45.0,
                    "relative_cost_reduction_pct": 32.14,
                },
                "sensitivity_analysis": [
                    {
                        "fn_to_fp_ratio": "2:1",
                        "optimal_threshold": 0.25,
                        "total_cost": 23.0,
                    },
                    {
                        "fn_to_fp_ratio": "10:1",
                        "optimal_threshold": 0.25,
                        "total_cost": 95.0,
                    },
                ],
                "calibration_assessment": {
                    "brier_score": 0.00041,
                    "log_loss": 0.005608,
                    "calibration_used": False,
                    "decision_rationale": "Retained original probabilities.",
                },
                "test_set_evaluated": False,
            }
        ),
        encoding="utf-8",
    )
    return model_path, provisional_meta_path, threshold_meta_path


def test_tracking_directory_and_experiment_creation_and_reuse(tmp_path: Path) -> None:
    """Custom tracking directory configures URI and creates/reuses an experiment safely."""
    custom_dir = tmp_path / "custom_mlruns"
    uri = get_tracking_uri(custom_dir)
    assert custom_dir.exists()
    assert uri.startswith("file://")

    uri1, exp_id1 = ensure_experiment(
        tracking_dir=custom_dir, experiment_name="FraudShield-Test"
    )
    uri2, exp_id2 = ensure_experiment(
        tracking_dir=custom_dir, experiment_name="FraudShield-Test"
    )

    assert uri1 == uri2
    assert exp_id1 == exp_id2


def test_log_tracked_run_params_metrics_tags_and_artifact_retrieval(
    tmp_path: Path,
) -> None:
    """Runs log params, metrics, tags, and downloadable artifacts."""
    tracking_dir = tmp_path / "mlruns"
    model_path, prov_meta, _ = _write_sample_artifacts(tmp_path / "artifacts")

    run_id = log_tracked_run(
        run_name="sample-rf-run",
        params={"n_estimators": 100, "class_weight": "balanced"},
        metrics={"val_pr_auc": 0.8714, "val_roc_auc": 0.9725},
        tags={"project": "FraudShield-AI", "selected_model": "true"},
        artifact_paths=[
            (model_path, "model_artifacts"),
            (prov_meta, "model_artifacts"),
        ],
        tracking_dir=tracking_dir,
        experiment_name="FraudShield-Test",
    )

    client = MlflowClient(tracking_uri=get_tracking_uri(tracking_dir))
    run = client.get_run(run_id)

    assert run.data.params["n_estimators"] == "100"
    assert run.data.params["class_weight"] == "balanced"
    assert run.data.metrics["val_pr_auc"] == pytest.approx(0.8714)
    assert run.data.metrics["val_roc_auc"] == pytest.approx(0.9725)
    assert run.data.tags["project"] == "FraudShield-AI"
    assert run.data.tags["selected_model"] == "true"

    downloaded_dir = Path(
        mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path="model_artifacts",
            tracking_uri=get_tracking_uri(tracking_dir),
            dst_path=str(tmp_path / "downloaded"),
        )
    )
    loaded_bundle = joblib.load(downloaded_dir / "provisional_model.joblib")
    assert loaded_bundle["model_name"] == "random_forest"


def test_invalid_metrics_are_filtered_and_marked_unavailable(tmp_path: Path) -> None:
    """NaN, infinite, None, and boolean metrics are never logged as numeric metrics."""
    valid, unavailable = sanitize_metrics(
        {
            "ok_metric": 0.85,
            "nan_metric": float("nan"),
            "inf_metric": np.inf,
            "neg_inf_metric": -np.inf,
            "none_metric": None,
            "bool_metric": True,
        }
    )
    assert valid == {"ok_metric": 0.85}
    assert set(unavailable) == {
        "nan_metric",
        "inf_metric",
        "neg_inf_metric",
        "none_metric",
        "bool_metric",
    }

    tracking_dir = tmp_path / "mlruns"
    run_id = log_tracked_run(
        run_name="invalid-metrics-run",
        params={"model_type": "Test"},
        metrics={
            "val_pr_auc": 0.5,
            "training_time_seconds": float("nan"),
            "val_f1": None,
        },
        tags={"project": "FraudShield-AI"},
        tracking_dir=tracking_dir,
        experiment_name="FraudShield-Test",
    )

    client = MlflowClient(tracking_uri=get_tracking_uri(tracking_dir))
    run = client.get_run(run_id)
    assert list(run.data.metrics.keys()) == ["val_pr_auc"]
    assert run.data.params["training_time_seconds_status"] == "unavailable"
    assert run.data.params["val_f1_status"] == "unavailable"


def test_missing_metadata_handled_gracefully(tmp_path: Path) -> None:
    """Missing JSON metadata files mark unavailable fields cleanly without raising."""
    missing_prov = tmp_path / "missing_provisional.json"
    missing_model = tmp_path / "missing_model.joblib"
    missing_thresh = tmp_path / "missing_threshold.json"

    p4_records = build_phase4_run_records(
        provisional_metadata_path=missing_prov,
        provisional_model_path=missing_model,
    )
    rf_rec = next(r for r in p4_records if r["run_name"] == "random-forest")
    assert rf_rec["params"]["metadata_status"] == "unavailable"
    assert rf_rec["metrics"]["val_pr_auc"] is None

    p5_rec = build_phase5_run_record(
        threshold_metadata_path=missing_thresh,
        provisional_metadata_path=missing_prov,
        provisional_model_path=missing_model,
    )
    assert p5_rec["params"]["metadata_status"] == "unavailable"
    assert p5_rec["metrics"]["selected_threshold"] is None

    # Logging with missing metadata still succeeds cleanly.
    tracking_dir = tmp_path / "mlruns"
    run_id = log_tracked_run(
        run_name=p5_rec["run_name"],
        params=p5_rec["params"],
        metrics=p5_rec["metrics"],
        tags=p5_rec["tags"],
        artifact_paths=p5_rec["artifact_paths"],
        tracking_dir=tracking_dir,
        experiment_name="FraudShield-Test",
    )
    client = MlflowClient(tracking_uri=get_tracking_uri(tracking_dir))
    assert client.get_run(run_id).data.params["metadata_status"] == "unavailable"


def test_track_all_experiments_logs_phase4_and_phase5_without_test_access(
    tmp_path: Path,
) -> None:
    """All 4 runs log cleanly, skip duplicates on rerun, and never access test splits."""
    tracking_dir = tmp_path / "mlruns"
    model_path, prov_meta, thresh_meta = _write_sample_artifacts(tmp_path / "artifacts")

    with patch(
        "fraudshield.data_preprocessing.prepare_datasets",
        side_effect=AssertionError(
            "prepare_datasets / test data must not be accessed!"
        ),
    ):
        first = track_all_experiments(
            tracking_dir=tracking_dir,
            experiment_name="FraudShield-AI",
            provisional_metadata_path=prov_meta,
            provisional_model_path=model_path,
            threshold_metadata_path=thresh_meta,
        )
        second = track_all_experiments(
            tracking_dir=tracking_dir,
            experiment_name="FraudShield-AI",
            provisional_metadata_path=prov_meta,
            provisional_model_path=model_path,
            threshold_metadata_path=thresh_meta,
        )

    assert set(first["run_ids"].keys()) == {
        "logistic-regression",
        "random-forest",
        "xgboost",
        "selected-model-threshold-optimization",
    }
    assert first["run_ids"] == second["run_ids"]

    client = MlflowClient(tracking_uri=first["tracking_uri"])
    rf_run = client.get_run(first["run_ids"]["random-forest"])
    assert rf_run.data.tags["selected_model"] == "true"
    assert rf_run.data.tags["test_set_evaluated"] == "false"
    assert rf_run.data.metrics["val_pr_auc"] == pytest.approx(0.8714)

    p5_run = client.get_run(first["run_ids"]["selected-model-threshold-optimization"])
    assert p5_run.data.tags["threshold_optimized"] == "true"
    assert p5_run.data.tags["cost_assumptions"] == "hypothetical_normalized_units"
    assert p5_run.data.tags["test_set_evaluated"] == "false"
    assert p5_run.data.metrics["selected_threshold"] == pytest.approx(0.25)
    assert p5_run.data.metrics["val_total_cost"] == pytest.approx(95.0)
    assert p5_run.data.metrics["sensitivity_2_to_1_threshold"] == pytest.approx(0.25)

    p5_artifacts = [a.path for a in client.list_artifacts(p5_run.info.run_id)]
    assert "threshold_artifacts" in p5_artifacts
    assert "model_artifacts" in p5_artifacts
