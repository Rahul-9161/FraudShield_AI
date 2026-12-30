"""Reusable local MLflow experiment tracking for FraudShield AI."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from fraudshield.model_training import DEFAULT_ARTIFACTS_DIR, DEFAULT_RANDOM_STATE

DEFAULT_TRACKING_DIR = Path("mlruns")
DEFAULT_EXPERIMENT_NAME = "FraudShield-AI"
DEFAULT_PROVISIONAL_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "provisional_model.joblib"
DEFAULT_PROVISIONAL_METADATA_PATH = (
    DEFAULT_ARTIFACTS_DIR / "provisional_model_metadata.json"
)
DEFAULT_THRESHOLD_METADATA_PATH = DEFAULT_ARTIFACTS_DIR / "threshold_metadata.json"

# Exact validation results recorded during Phase 4 (42,722 validation rows, 56 frauds).
PHASE4_RECORDED_COMPARISON: dict[str, dict[str, Any]] = {
    "logistic-regression": {
        "model_type": "LogisticRegression",
        "feature_type": "scaled",
        "selected_model": False,
        "params": {
            "model_type": "LogisticRegression",
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": DEFAULT_RANDOM_STATE,
            "feature_type": "scaled",
            "temporary_threshold": 0.5,
        },
        "metrics": {
            "val_roc_auc": 0.982762,
            "val_pr_auc": 0.839355,
            "val_precision": 0.053007,
            "val_recall": 0.928571,
            "val_f1": 0.100289,
            "training_time_seconds": 0.834,
        },
        "metrics_source": "phase4_recorded_validation_comparison",
    },
    "xgboost": {
        "model_type": "XGBClassifier",
        "feature_type": "unscaled",
        "selected_model": False,
        "params": {
            "model_type": "XGBClassifier",
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": round(198980 / 384, 6),
            "eval_metric": "aucpr",
            "random_state": DEFAULT_RANDOM_STATE,
            "feature_type": "unscaled",
            "temporary_threshold": 0.5,
        },
        "metrics": {
            "val_roc_auc": 0.987499,
            "val_pr_auc": 0.845037,
            "val_precision": 0.977273,
            "val_recall": 0.767857,
            "val_f1": 0.860000,
            "training_time_seconds": 4.242,
        },
        "metrics_source": "phase4_recorded_validation_comparison",
    },
}


def get_tracking_uri(tracking_dir: str | Path = DEFAULT_TRACKING_DIR) -> str:
    """Create the local tracking directory if absent and return its file:// URI."""
    path = Path(tracking_dir).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path.as_uri()


def ensure_experiment(
    tracking_dir: str | Path = DEFAULT_TRACKING_DIR,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
) -> tuple[str, str]:
    """Configure local MLflow tracking URI and return (tracking_uri, experiment_id)."""
    tracking_uri = get_tracking_uri(tracking_dir)
    mlflow.set_tracking_uri(tracking_uri)

    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        experiment_id = mlflow.create_experiment(experiment_name)
    else:
        experiment_id = existing.experiment_id

    mlflow.set_experiment(experiment_name)
    return tracking_uri, experiment_id


def sanitize_params(params: dict[str, Any], max_len: int = 500) -> dict[str, str]:
    """Convert parameter values to bounded strings compatible with MLflow parameter limits."""
    cleaned: dict[str, str] = {}
    for key, value in params.items():
        text = "None" if value is None else str(value)
        cleaned[str(key)] = text[:max_len]
    return cleaned


def sanitize_metrics(metrics: dict[str, Any]) -> tuple[dict[str, float], list[str]]:
    """Keep only finite numeric metrics; report missing or non-finite keys separately."""
    valid: dict[str, float] = {}
    unavailable: list[str] = []

    for key, value in metrics.items():
        if value is None or isinstance(value, bool):
            unavailable.append(str(key))
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            unavailable.append(str(key))
            continue

        if not math.isfinite(numeric):
            unavailable.append(str(key))
            continue
        valid[str(key)] = numeric

    return valid, unavailable


def load_optional_json(path: str | Path) -> dict[str, Any] | None:
    """Load a JSON file if it exists, returning None when missing."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def find_existing_run_id(
    tracking_uri: str,
    experiment_id: str,
    run_name: str,
) -> str | None:
    """Return existing run_id matching run_name in experiment_id, or None if not found."""
    client = MlflowClient(tracking_uri=tracking_uri)
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.mlflow.runName = '{run_name}'",
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def log_tracked_run(
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    tags: dict[str, str],
    artifact_paths: Sequence[tuple[str | Path, str | None]] = (),
    tracking_dir: str | Path = DEFAULT_TRACKING_DIR,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    skip_if_exists: bool = True,
) -> str:
    """Log one MLflow run with sanitized parameters, finite metrics, tags, and artifacts."""
    tracking_uri, experiment_id = ensure_experiment(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
    )

    if skip_if_exists:
        existing_run_id = find_existing_run_id(tracking_uri, experiment_id, run_name)
        if existing_run_id is not None:
            return existing_run_id

    valid_metrics, unavailable_metrics = sanitize_metrics(metrics)
    clean_params = sanitize_params(params)
    for missing_key in unavailable_metrics:
        clean_params[f"{missing_key}_status"] = "unavailable"

    clean_tags = {str(k): str(v) for k, v in tags.items()}
    if unavailable_metrics:
        clean_tags["unavailable_metrics"] = ",".join(unavailable_metrics)

    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name) as active_run:
        mlflow.set_tags(clean_tags)
        if clean_params:
            mlflow.log_params(clean_params)
        if valid_metrics:
            mlflow.log_metrics(valid_metrics)

        for local_path, artifact_subdir in artifact_paths:
            src = Path(local_path)
            if src.exists():
                mlflow.log_artifact(str(src), artifact_path=artifact_subdir)

        return active_run.info.run_id


def build_random_forest_record(
    provisional_metadata_path: str | Path = DEFAULT_PROVISIONAL_METADATA_PATH,
    provisional_model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
) -> dict[str, Any]:
    """Construct the MLflow payload for the Phase 4 selected Random Forest model."""
    meta = load_optional_json(provisional_metadata_path)
    if meta is None:
        return {
            "run_name": "random-forest",
            "params": {
                "model_type": "RandomForestClassifier",
                "feature_type": "unscaled",
                "metadata_status": "unavailable",
            },
            "metrics": {
                "val_roc_auc": None,
                "val_pr_auc": None,
                "val_precision": None,
                "val_recall": None,
                "val_f1": None,
                "training_time_seconds": None,
            },
            "tags": {
                "project": "FraudShield-AI",
                "phase": "phase4_model_comparison",
                "model_name": "random_forest",
                "feature_type": "unscaled",
                "dataset_split_strategy": "chronological_70_15_15",
                "selected_model": "true",
                "threshold_optimized": "false",
                "test_set_evaluated": "false",
                "metadata_status": "unavailable",
            },
            "artifact_paths": [(provisional_model_path, "model_artifacts")],
        }

    raw_params = meta.get("params", {})
    val_metrics = meta.get("validation_metrics", {})
    params = {
        "model_type": "RandomForestClassifier",
        "feature_type": meta.get("feature_type", "unscaled"),
        "selection_metric": meta.get("selection_metric", "validation_pr_auc"),
        "temporary_threshold": meta.get("temporary_threshold", 0.5),
        "n_estimators": raw_params.get("n_estimators"),
        "max_depth": raw_params.get("max_depth"),
        "min_samples_leaf": raw_params.get("min_samples_leaf"),
        "class_weight": raw_params.get("class_weight"),
        "random_state": raw_params.get("random_state"),
        "n_features": len(meta.get("feature_names", [])),
    }
    metrics = {
        "val_roc_auc": val_metrics.get("roc_auc"),
        "val_pr_auc": val_metrics.get("pr_auc"),
        "val_precision": val_metrics.get("precision"),
        "val_recall": val_metrics.get("recall"),
        "val_f1": val_metrics.get("f1"),
        "training_time_seconds": val_metrics.get("training_time_seconds"),
    }
    tags = {
        "project": "FraudShield-AI",
        "phase": "phase4_model_comparison",
        "model_name": str(meta.get("model_name", "random_forest")),
        "feature_type": str(meta.get("feature_type", "unscaled")),
        "dataset_split_strategy": "chronological_70_15_15",
        "selected_model": "true",
        "threshold_optimized": "false",
        "test_set_evaluated": str(meta.get("test_set_evaluated", False)).lower(),
        "metrics_source": "provisional_model_metadata.json",
    }
    artifact_paths: list[tuple[str | Path, str | None]] = [
        (provisional_model_path, "model_artifacts"),
        (provisional_metadata_path, "model_artifacts"),
    ]
    return {
        "run_name": "random-forest",
        "params": params,
        "metrics": metrics,
        "tags": tags,
        "artifact_paths": artifact_paths,
    }


def build_phase4_run_records(
    provisional_metadata_path: str | Path = DEFAULT_PROVISIONAL_METADATA_PATH,
    provisional_model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
) -> list[dict[str, Any]]:
    """Build MLflow run payloads for Logistic Regression, Random Forest, and XGBoost."""
    records: list[dict[str, Any]] = []
    for run_name in ("logistic-regression", "xgboost"):
        spec = PHASE4_RECORDED_COMPARISON[run_name]
        model_key = run_name.replace("-", "_")
        records.append(
            {
                "run_name": run_name,
                "params": spec["params"],
                "metrics": spec["metrics"],
                "tags": {
                    "project": "FraudShield-AI",
                    "phase": "phase4_model_comparison",
                    "model_name": model_key,
                    "feature_type": spec["feature_type"],
                    "dataset_split_strategy": "chronological_70_15_15",
                    "selected_model": "false",
                    "threshold_optimized": "false",
                    "test_set_evaluated": "false",
                    "metrics_source": spec["metrics_source"],
                },
                "artifact_paths": [],
            }
        )

    records.insert(
        1,
        build_random_forest_record(
            provisional_metadata_path=provisional_metadata_path,
            provisional_model_path=provisional_model_path,
        ),
    )
    return records


def build_phase5_run_record(
    threshold_metadata_path: str | Path = DEFAULT_THRESHOLD_METADATA_PATH,
    provisional_metadata_path: str | Path = DEFAULT_PROVISIONAL_METADATA_PATH,
    provisional_model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
) -> dict[str, Any]:
    """Construct the MLflow payload for Phase 5 threshold optimization and cost analysis."""
    meta = load_optional_json(threshold_metadata_path)
    if meta is None:
        return {
            "run_name": "selected-model-threshold-optimization",
            "params": {
                "metadata_status": "unavailable",
                "cost_assumptions_hypothetical": "true",
            },
            "metrics": {
                "selected_threshold": None,
                "default_threshold": None,
                "val_total_cost": None,
            },
            "tags": {
                "project": "FraudShield-AI",
                "phase": "phase5_threshold_optimization",
                "model_name": "random_forest",
                "feature_type": "unscaled",
                "dataset_split_strategy": "chronological_70_15_15",
                "selected_model": "true",
                "threshold_optimized": "false",
                "test_set_evaluated": "false",
                "metadata_status": "unavailable",
            },
            "artifact_paths": [],
        }

    cost_info = meta.get("cost_assumptions", {})
    sel_metrics = meta.get("validation_metrics_at_selected_threshold", {})
    cost_cmp = meta.get("cost_comparison", {})
    cal_info = meta.get("calibration_assessment", {})
    sensitivity = meta.get("sensitivity_analysis", [])

    params: dict[str, Any] = {
        "model_name": meta.get("model_name"),
        "feature_type": meta.get("feature_type"),
        "selection_criterion": meta.get("selection_criterion"),
        "tie_breaking_rule": meta.get("tie_breaking_rule"),
        "cost_units": cost_info.get("cost_units"),
        "is_hypothetical_cost": cost_info.get("is_hypothetical", True),
        "calibration_used": cal_info.get("calibration_used"),
        "calibration_decision_rationale": cal_info.get("decision_rationale"),
        "sensitivity_ratios": ", ".join(
            str(item.get("fn_to_fp_ratio")) for item in sensitivity
        ),
    }

    metrics: dict[str, Any] = {
        "selected_threshold": meta.get("selected_threshold"),
        "default_threshold": meta.get("default_threshold"),
        "fp_cost_unit": cost_info.get("fp_cost_unit"),
        "fn_cost_unit": cost_info.get("fn_cost_unit"),
        "val_precision": sel_metrics.get("precision"),
        "val_recall": sel_metrics.get("recall"),
        "val_f1": sel_metrics.get("f1"),
        "val_fp": sel_metrics.get("fp"),
        "val_fn": sel_metrics.get("fn"),
        "val_tp": sel_metrics.get("tp"),
        "val_tn": sel_metrics.get("tn"),
        "val_total_cost": sel_metrics.get("total_cost"),
        "val_avg_cost_per_transaction": sel_metrics.get("avg_cost_per_transaction"),
        "default_val_total_cost": cost_cmp.get("default_total_cost"),
        "cost_reduction_units": cost_cmp.get("cost_reduction_units"),
        "relative_cost_reduction_pct": cost_cmp.get("relative_cost_reduction_pct"),
        "val_brier_score": cal_info.get("brier_score"),
        "val_log_loss": cal_info.get("log_loss"),
    }

    for item in sensitivity:
        ratio_key = str(item.get("fn_to_fp_ratio", "")).replace(":", "_to_")
        if ratio_key:
            metrics[f"sensitivity_{ratio_key}_threshold"] = item.get(
                "optimal_threshold"
            )
            metrics[f"sensitivity_{ratio_key}_total_cost"] = item.get("total_cost")

    tags = {
        "project": "FraudShield-AI",
        "phase": "phase5_threshold_optimization",
        "model_name": str(meta.get("model_name", "random_forest")),
        "feature_type": str(meta.get("feature_type", "unscaled")),
        "dataset_split_strategy": "chronological_70_15_15",
        "selected_model": "true",
        "threshold_optimized": "true",
        "cost_assumptions": "hypothetical_normalized_units",
        "test_set_evaluated": str(meta.get("test_set_evaluated", False)).lower(),
    }

    artifact_paths: list[tuple[str | Path, str | None]] = [
        (threshold_metadata_path, "threshold_artifacts"),
        (provisional_model_path, "model_artifacts"),
        (provisional_metadata_path, "model_artifacts"),
    ]

    return {
        "run_name": "selected-model-threshold-optimization",
        "params": params,
        "metrics": metrics,
        "tags": tags,
        "artifact_paths": artifact_paths,
    }


def track_all_experiments(
    tracking_dir: str | Path = DEFAULT_TRACKING_DIR,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    provisional_metadata_path: str | Path = DEFAULT_PROVISIONAL_METADATA_PATH,
    provisional_model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
    threshold_metadata_path: str | Path = DEFAULT_THRESHOLD_METADATA_PATH,
    skip_if_exists: bool = True,
) -> dict[str, Any]:
    """Record Phase 4 comparison runs and Phase 5 threshold optimization in MLflow."""
    tracking_uri, experiment_id = ensure_experiment(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
    )

    run_records = build_phase4_run_records(
        provisional_metadata_path=provisional_metadata_path,
        provisional_model_path=provisional_model_path,
    )
    run_records.append(
        build_phase5_run_record(
            threshold_metadata_path=threshold_metadata_path,
            provisional_metadata_path=provisional_metadata_path,
            provisional_model_path=provisional_model_path,
        )
    )

    run_ids: dict[str, str] = {}
    for record in run_records:
        run_id = log_tracked_run(
            run_name=record["run_name"],
            params=record["params"],
            metrics=record["metrics"],
            tags=record["tags"],
            artifact_paths=record["artifact_paths"],
            tracking_dir=tracking_dir,
            experiment_name=experiment_name,
            skip_if_exists=skip_if_exists,
        )
        run_ids[record["run_name"]] = run_id

    return {
        "tracking_uri": tracking_uri,
        "experiment_id": experiment_id,
        "experiment_name": experiment_name,
        "run_ids": run_ids,
    }


if __name__ == "__main__":
    summary = track_all_experiments()
    client = MlflowClient(tracking_uri=summary["tracking_uri"])
    print(f"Tracking URI: {summary['tracking_uri']}")
    print(f"Experiment: {summary['experiment_name']} (id={summary['experiment_id']})")
    for name, rid in summary["run_ids"].items():
        run = client.get_run(rid)
        artifacts = [a.path for a in client.list_artifacts(rid)]
        print(
            f"  - {name}: run_id={rid}, status={run.info.status}, artifacts={artifacts}"
        )
