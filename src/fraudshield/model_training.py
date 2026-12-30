"""Model training, validation evaluation, comparison, and provisional selection for FraudShield AI."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraudshield.data_preprocessing import PreparedDatasets, prepare_datasets

DEFAULT_RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.5
DEFAULT_ARTIFACTS_DIR = Path("artifacts")


@dataclass(frozen=True)
class ModelResult:
    """Trained candidate model with its configuration, timing, and validation metrics."""

    name: str
    feature_type: str  # "scaled" or "unscaled"
    model: Any
    params: dict[str, Any]
    training_time_seconds: float
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]
    threshold: float = DEFAULT_THRESHOLD


def compute_scale_pos_weight(y_train: pd.Series | np.ndarray) -> float:
    """Compute negative-to-positive ratio strictly from training labels."""
    y_arr = np.asarray(y_train)
    neg_count = int((y_arr == 0).sum())
    pos_count = int((y_arr == 1).sum())
    if pos_count == 0:
        raise ValueError(
            "Cannot compute scale_pos_weight with 0 positive training samples."
        )
    return neg_count / pos_count


def build_candidate_models(
    y_train: pd.Series | np.ndarray,
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_estimators: int = 100,
    xgb_estimators: int = 200,
) -> list[tuple[str, str, Any]]:
    """Initialize Logistic Regression, Random Forest, and XGBoost candidate models."""
    from xgboost import XGBClassifier

    scale_pos_weight = compute_scale_pos_weight(y_train)

    logistic_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )
    rf_model = RandomForestClassifier(
        n_estimators=rf_estimators,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )
    xgb_model = XGBClassifier(
        n_estimators=xgb_estimators,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=random_state,
    )

    return [
        ("logistic_regression", "scaled", logistic_model),
        ("random_forest", "unscaled", rf_model),
        ("xgboost", "unscaled", xgb_model),
    ]


def evaluate_binary_classifier(
    model: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute ranking and thresholded validation metrics using a temporary threshold."""
    y_proba = np.asarray(model.predict_proba(X_val)[:, 1], dtype=float)
    if y_proba.shape != (len(X_val),):
        raise ValueError(
            f"Unexpected probability shape {y_proba.shape}; expected ({len(X_val)},)."
        )
    if not np.all(np.isfinite(y_proba)):
        raise ValueError("Predicted probabilities contain non-finite values.")
    if np.any((y_proba < 0.0) | (y_proba > 1.0)):
        raise ValueError("Predicted probabilities must lie within [0.0, 1.0].")

    y_true = np.asarray(y_val, dtype=int)
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def train_and_evaluate_models(
    X_train_unscaled: pd.DataFrame,
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    X_val_unscaled: pd.DataFrame,
    X_val_scaled: pd.DataFrame,
    y_val: pd.Series,
    random_state: int = DEFAULT_RANDOM_STATE,
    rf_estimators: int = 100,
    xgb_estimators: int = 200,
) -> list[ModelResult]:
    """Train all three models strictly on train splits and evaluate on validation splits."""
    candidates = build_candidate_models(
        y_train=y_train,
        random_state=random_state,
        rf_estimators=rf_estimators,
        xgb_estimators=xgb_estimators,
    )

    results: list[ModelResult] = []
    for name, feature_type, model in candidates:
        X_tr = X_train_scaled if feature_type == "scaled" else X_train_unscaled
        X_va = X_val_scaled if feature_type == "scaled" else X_val_unscaled

        start = time.perf_counter()
        model.fit(X_tr, y_train)
        elapsed = time.perf_counter() - start

        metrics = evaluate_binary_classifier(
            model=model,
            X_val=X_va,
            y_val=y_val,
            threshold=DEFAULT_THRESHOLD,
        )
        results.append(
            ModelResult(
                name=name,
                feature_type=feature_type,
                model=model,
                params=model.get_params(),
                training_time_seconds=elapsed,
                roc_auc=metrics["roc_auc"],
                pr_auc=metrics["pr_auc"],
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1"],
                confusion_matrix=metrics["confusion_matrix"],
                threshold=DEFAULT_THRESHOLD,
            )
        )

    return results


def select_provisional_model(
    results: list[ModelResult],
    simplicity_tolerance: float = 0.005,
) -> ModelResult:
    """Select provisional candidate primarily by validation PR-AUC, preferring simplicity on ties."""
    if not results:
        raise ValueError("No model results provided for selection.")

    simplicity_rank = {
        "logistic_regression": 0,
        "random_forest": 1,
        "xgboost": 2,
    }
    best_pr_auc = max(r.pr_auc for r in results)

    near_best = [r for r in results if (best_pr_auc - r.pr_auc) <= simplicity_tolerance]
    near_best.sort(
        key=lambda r: (
            simplicity_rank.get(r.name, 99),
            -r.pr_auc,
            r.training_time_seconds,
        )
    )
    return near_best[0]


def save_provisional_model(
    selected: ModelResult,
    prepared: PreparedDatasets,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> tuple[Path, Path]:
    """Persist only the selected provisional model and its reproducibility metadata."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / "provisional_model.joblib"
    metadata_path = out_dir / "provisional_model_metadata.json"

    bundle: dict[str, Any] = {
        "model_name": selected.name,
        "feature_type": selected.feature_type,
        "model": selected.model,
        "scaler": prepared.scaler if selected.feature_type == "scaled" else None,
        "feature_names": list(prepared.X_train.columns),
    }
    joblib.dump(bundle, model_path)

    metadata = {
        "model_name": selected.name,
        "feature_type": selected.feature_type,
        "selection_metric": "validation_pr_auc",
        "temporary_threshold": selected.threshold,
        "feature_names": list(prepared.X_train.columns),
        "params": {
            k: v
            for k, v in selected.params.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        },
        "validation_metrics": {
            "roc_auc": selected.roc_auc,
            "pr_auc": selected.pr_auc,
            "precision": selected.precision,
            "recall": selected.recall,
            "f1": selected.f1,
            "confusion_matrix": selected.confusion_matrix,
            "training_time_seconds": selected.training_time_seconds,
        },
        "test_set_evaluated": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return model_path, metadata_path


def format_comparison_table(results: list[ModelResult]) -> str:
    """Format validation comparison results into a readable table."""
    rows = [
        {
            "Model": r.name,
            "Features": r.feature_type,
            "Train_s": round(r.training_time_seconds, 3),
            "ROC_AUC": round(r.roc_auc, 6),
            "PR_AUC": round(r.pr_auc, 6),
            "Precision@0.5": round(r.precision, 6),
            "Recall@0.5": round(r.recall, 6),
            "F1@0.5": round(r.f1, 6),
            "CM_[[TN,FP],[FN,TP]]": str(r.confusion_matrix),
        }
        for r in sorted(results, key=lambda item: item.pr_auc, reverse=True)
    ]
    return pd.DataFrame(rows).to_string(index=False)


def run_phase4_comparison(
    file_path: str | Path = Path("data/raw/creditcard.csv"),
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    save_selected: bool = True,
) -> tuple[list[ModelResult], ModelResult, tuple[Path, Path] | None]:
    """Run Phase 4 training and validation comparison without touching the test set."""
    prepared = prepare_datasets(file_path=file_path)

    # Test splits (X_test, X_test_scaled, y_test) are intentionally never passed downstream.
    results = train_and_evaluate_models(
        X_train_unscaled=prepared.X_train,
        X_train_scaled=prepared.X_train_scaled,
        y_train=prepared.y_train,
        X_val_unscaled=prepared.X_val,
        X_val_scaled=prepared.X_val_scaled,
        y_val=prepared.y_val,
        random_state=DEFAULT_RANDOM_STATE,
    )
    selected = select_provisional_model(results)

    saved_paths = (
        save_provisional_model(selected, prepared, artifacts_dir=artifacts_dir)
        if save_selected
        else None
    )
    return results, selected, saved_paths


if __name__ == "__main__":
    model_results, chosen_model, paths = run_phase4_comparison()
    print("=== Phase 4 Validation Model Comparison (Threshold = 0.5 temporary) ===")
    print(format_comparison_table(model_results))
    print(
        f"\nProvisional selected model: {chosen_model.name} (features={chosen_model.feature_type})"
    )
    print(f"PR-AUC={chosen_model.pr_auc:.6f}, ROC-AUC={chosen_model.roc_auc:.6f}")
    if paths is not None:
        print(f"Saved provisional artifact: {paths[0]}")
        print(f"Saved metadata: {paths[1]}")
