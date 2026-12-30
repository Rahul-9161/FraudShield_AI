"""Validation-only threshold optimization, business-cost analysis, and calibration assessment."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, log_loss

from fraudshield.data_preprocessing import prepare_datasets
from fraudshield.model_training import DEFAULT_ARTIFACTS_DIR, DEFAULT_THRESHOLD

DEFAULT_PROVISIONAL_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "provisional_model.joblib"
DEFAULT_THRESHOLD_METADATA_FILENAME = "threshold_metadata.json"
DEFAULT_FP_COST = 1.0
DEFAULT_FN_COST = 10.0
COARSE_THRESHOLDS: tuple[float, ...] = (
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
)
FINE_THRESHOLDS: tuple[float, ...] = tuple(
    round(float(x), 2) for x in np.linspace(0.01, 0.99, 99)
)
DEFAULT_COST_SCENARIOS: tuple[tuple[float, float], ...] = (
    (1.0, 2.0),
    (1.0, 5.0),
    (1.0, 10.0),
    (1.0, 20.0),
)
TIE_BREAKING_RULE = (
    "Minimum (total_cost, false_negatives, -f1, abs(threshold - 0.5), threshold)"
)


@dataclass(frozen=True)
class ThresholdEvaluation:
    """Classification metrics and normalized cost breakdown at a single threshold."""

    threshold: float
    tp: int
    tn: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    fraud_detection_rate: float
    false_positive_rate: float
    fp_cost_unit: float
    fn_cost_unit: float
    fp_cost_total: float
    fn_cost_total: float
    total_cost: float
    avg_cost_per_transaction: float


def load_provisional_model_bundle(
    model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
) -> dict[str, Any]:
    """Load the persisted Phase 4 model bundle and verify expected keys."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Provisional model artifact not found: {path}")

    bundle = joblib.load(path)
    required_keys = {"model_name", "feature_type", "model", "scaler", "feature_names"}
    missing = required_keys - set(bundle.keys())
    if missing:
        raise ValueError(f"Model bundle missing required keys: {sorted(missing)}")
    if bundle["feature_type"] not in {"scaled", "unscaled"}:
        raise ValueError(f"Unsupported feature_type: {bundle['feature_type']}")
    return bundle


def validate_probabilities(
    y_true: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate binary ground-truth labels and predicted positive-class probabilities."""
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba, dtype=float)

    if y_true_arr.ndim != 1 or y_proba_arr.ndim != 1:
        raise ValueError(
            f"Expected 1D arrays; got y_true.ndim={y_true_arr.ndim}, y_proba.ndim={y_proba_arr.ndim}."
        )
    if len(y_true_arr) == 0:
        raise ValueError("Evaluation arrays must not be empty.")
    if len(y_true_arr) != len(y_proba_arr):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_true_arr)} vs len(y_proba)={len(y_proba_arr)}."
        )
    if not np.all(np.isfinite(y_proba_arr)):
        raise ValueError("Predicted probabilities contain non-finite values.")
    if np.any((y_proba_arr < 0.0) | (y_proba_arr > 1.0)):
        raise ValueError("Predicted probabilities must lie within [0.0, 1.0].")

    unique_labels = set(np.unique(y_true_arr).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"y_true must contain only 0 and 1; found {sorted(unique_labels)}."
        )

    return y_true_arr.astype(int), y_proba_arr


def predict_positive_probabilities(
    bundle: dict[str, Any],
    X: pd.DataFrame,
) -> np.ndarray:
    """Apply the bundle's preprocessing convention and return class-1 probabilities."""
    feature_names = list(bundle["feature_names"])
    missing_cols = [col for col in feature_names if col not in X.columns]
    if missing_cols:
        raise ValueError(
            f"Input DataFrame missing expected feature columns: {missing_cols}"
        )

    X_ordered = X[feature_names]
    if bundle["feature_type"] == "scaled":
        scaler = bundle["scaler"]
        if scaler is None:
            raise ValueError(
                "Bundle specifies 'scaled' features but contains scaler=None."
            )
        X_input = pd.DataFrame(
            scaler.transform(X_ordered),
            columns=feature_names,
            index=X_ordered.index,
        )
    else:
        X_input = X_ordered

    model = bundle["model"]
    proba_matrix = np.asarray(model.predict_proba(X_input), dtype=float)
    if proba_matrix.ndim != 2 or proba_matrix.shape[0] != len(X_input):
        raise ValueError(f"Unexpected predict_proba shape: {proba_matrix.shape}")

    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError(
                f"Positive class '1' not found in model.classes_: {classes}"
            )
        pos_idx = classes.index(1)
    else:
        if proba_matrix.shape[1] < 2:
            raise ValueError("predict_proba output must have at least 2 columns.")
        pos_idx = 1

    y_proba = proba_matrix[:, pos_idx]
    if not np.all(np.isfinite(y_proba)) or np.any((y_proba < 0.0) | (y_proba > 1.0)):
        raise ValueError(
            "Model returned invalid probabilities outside [0.0, 1.0] or non-finite."
        )
    return y_proba


def compute_business_cost(
    fp: int,
    fn: int,
    total_samples: int,
    fp_cost: float = DEFAULT_FP_COST,
    fn_cost: float = DEFAULT_FN_COST,
) -> dict[str, float]:
    """Compute normalized hypothetical business cost and per-transaction average."""
    if total_samples <= 0:
        raise ValueError("total_samples must be strictly positive.")
    if (
        not np.isfinite(fp_cost)
        or not np.isfinite(fn_cost)
        or fp_cost < 0
        or fn_cost < 0
    ):
        raise ValueError("fp_cost and fn_cost must be finite and non-negative.")

    fp_cost_total = float(fp * fp_cost)
    fn_cost_total = float(fn * fn_cost)
    total_cost = fp_cost_total + fn_cost_total
    return {
        "fp_cost_total": fp_cost_total,
        "fn_cost_total": fn_cost_total,
        "total_cost": total_cost,
        "avg_cost_per_transaction": total_cost / total_samples,
    }


def _validate_thresholds(thresholds: Sequence[float]) -> list[float]:
    """Validate that threshold values are non-empty, finite, and within [0.0, 1.0]."""
    validated = [float(t) for t in thresholds]
    if not validated:
        raise ValueError("thresholds must not be empty.")
    for t in validated:
        if not np.isfinite(t) or t < 0.0 or t > 1.0:
            raise ValueError(
                f"Invalid threshold {t}; expected finite value within [0.0, 1.0]."
            )
    return validated


def evaluate_thresholds(
    y_true: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray,
    thresholds: Sequence[float] = COARSE_THRESHOLDS,
    fp_cost: float = DEFAULT_FP_COST,
    fn_cost: float = DEFAULT_FN_COST,
) -> list[ThresholdEvaluation]:
    """Evaluate classification metrics and normalized business cost across thresholds."""
    y_true_arr, y_proba_arr = validate_probabilities(y_true, y_proba)
    valid_thresholds = _validate_thresholds(thresholds)
    total_samples = len(y_true_arr)

    evaluations: list[ThresholdEvaluation] = []
    for th in valid_thresholds:
        y_pred = (y_proba_arr >= th).astype(int)
        tn, fp, fn, tp = (
            int(v) for v in confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
        )

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        cost_info = compute_business_cost(
            fp=fp,
            fn=fn,
            total_samples=total_samples,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )

        evaluations.append(
            ThresholdEvaluation(
                threshold=th,
                tp=tp,
                tn=tn,
                fp=fp,
                fn=fn,
                precision=precision,
                recall=recall,
                f1=f1,
                fraud_detection_rate=recall,
                false_positive_rate=fpr,
                fp_cost_unit=float(fp_cost),
                fn_cost_unit=float(fn_cost),
                fp_cost_total=cost_info["fp_cost_total"],
                fn_cost_total=cost_info["fn_cost_total"],
                total_cost=cost_info["total_cost"],
                avg_cost_per_transaction=cost_info["avg_cost_per_transaction"],
            )
        )
    return evaluations


def select_optimal_threshold(
    evaluations: Sequence[ThresholdEvaluation],
) -> ThresholdEvaluation:
    """Select the minimum-cost threshold using deterministic tie-breaking."""
    if not evaluations:
        raise ValueError("Cannot select optimal threshold from empty evaluations.")

    return min(
        evaluations,
        key=lambda ev: (
            ev.total_cost,
            ev.fn,
            -ev.f1,
            abs(ev.threshold - DEFAULT_THRESHOLD),
            ev.threshold,
        ),
    )


def run_cost_sensitivity_analysis(
    y_true: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray,
    thresholds: Sequence[float] = FINE_THRESHOLDS,
    cost_scenarios: Sequence[tuple[float, float]] = DEFAULT_COST_SCENARIOS,
) -> list[dict[str, Any]]:
    """Find the minimum-cost validation threshold across multiple FN:FP cost ratios."""
    if not cost_scenarios:
        raise ValueError("cost_scenarios must not be empty.")

    scenario_results: list[dict[str, Any]] = []
    for fp_cost, fn_cost in cost_scenarios:
        evals = evaluate_thresholds(
            y_true=y_true,
            y_proba=y_proba,
            thresholds=thresholds,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        best = select_optimal_threshold(evals)
        ratio_label = (
            f"{int(fn_cost)}:{int(fp_cost)}"
            if float(fn_cost).is_integer() and float(fp_cost).is_integer()
            else f"{fn_cost:g}:{fp_cost:g}"
        )
        scenario_results.append(
            {
                "fn_to_fp_ratio": ratio_label,
                "fp_cost_unit": float(fp_cost),
                "fn_cost_unit": float(fn_cost),
                "optimal_threshold": best.threshold,
                "total_cost": best.total_cost,
                "avg_cost_per_transaction": best.avg_cost_per_transaction,
                "tp": best.tp,
                "fp": best.fp,
                "fn": best.fn,
                "tn": best.tn,
                "precision": best.precision,
                "recall": best.recall,
                "f1": best.f1,
                "fraud_detection_rate": best.fraud_detection_rate,
                "false_positive_rate": best.false_positive_rate,
            }
        )
    return scenario_results


def assess_probability_calibration(
    y_true: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Assess probability calibration on validation data using Brier score, log loss, and bins."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    y_true_arr, y_proba_arr = validate_probabilities(y_true, y_proba)
    prevalence = float(y_true_arr.mean())
    brier = float(brier_score_loss(y_true_arr, y_proba_arr))
    logloss = float(log_loss(y_true_arr, y_proba_arr, labels=[0, 1]))
    baseline_brier = prevalence * (1.0 - prevalence)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_stats: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        mask = (
            (y_proba_arr >= lo) & (y_proba_arr <= hi)
            if idx == n_bins - 1
            else (y_proba_arr >= lo) & (y_proba_arr < hi)
        )
        count = int(mask.sum())
        positives = int(y_true_arr[mask].sum()) if count > 0 else 0
        bin_stats.append(
            {
                "bin_range": f"[{lo:.1f}, {hi:.1f}{']' if idx == n_bins - 1 else ')'}",
                "count": count,
                "positives": positives,
                "mean_predicted_prob": float(y_proba_arr[mask].mean())
                if count > 0
                else None,
                "observed_fraction_positive": float(y_true_arr[mask].mean())
                if count > 0
                else None,
            }
        )

    return {
        "validation_prevalence": prevalence,
        "brier_score": brier,
        "baseline_prevalence_brier_score": baseline_brier,
        "log_loss": logloss,
        "bins": bin_stats,
        "calibration_used": False,
        "decision_rationale": (
            "Retained original Random Forest probabilities without post-hoc calibration. "
            f"Validation Brier score ({brier:.6f} vs {baseline_brier:.6f} base-rate Brier) "
            f"and log loss ({logloss:.6f}) are low, and monotonic calibration does not change "
            "ranking or achievable cost-optimal (FP, FN) operating points while avoiding extra "
            "complexity or duplicate model artifacts."
        ),
    }


def save_threshold_metadata(
    bundle: dict[str, Any],
    model_path: str | Path,
    selected_eval: ThresholdEvaluation,
    default_eval: ThresholdEvaluation,
    coarse_evals: Sequence[ThresholdEvaluation],
    sensitivity_results: Sequence[dict[str, Any]],
    calibration_report: dict[str, Any],
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
) -> Path:
    """Persist Phase 5 threshold selection and cost-analysis metadata as JSON."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / DEFAULT_THRESHOLD_METADATA_FILENAME

    cost_diff = default_eval.total_cost - selected_eval.total_cost
    rel_reduction_pct = (
        (cost_diff / default_eval.total_cost) * 100.0
        if default_eval.total_cost > 0
        else 0.0
    )

    payload = {
        "model_name": bundle["model_name"],
        "model_artifact_path": str(model_path),
        "feature_type": bundle["feature_type"],
        "selection_criterion": "minimum_validation_total_cost",
        "tie_breaking_rule": TIE_BREAKING_RULE,
        "default_threshold": default_eval.threshold,
        "selected_threshold": selected_eval.threshold,
        "cost_assumptions": {
            "fp_cost_unit": selected_eval.fp_cost_unit,
            "fn_cost_unit": selected_eval.fn_cost_unit,
            "cost_units": "normalized_hypothetical_units",
            "is_hypothetical": True,
            "note": (
                "Cost units are illustrative assumptions for relative trade-off analysis, "
                "not real banking economics or actual financial losses."
            ),
        },
        "validation_metrics_at_selected_threshold": asdict(selected_eval),
        "validation_metrics_at_default_threshold": asdict(default_eval),
        "cost_comparison": {
            "default_total_cost": default_eval.total_cost,
            "selected_total_cost": selected_eval.total_cost,
            "cost_reduction_units": cost_diff,
            "relative_cost_reduction_pct": rel_reduction_pct,
        },
        "coarse_threshold_sweep": [asdict(ev) for ev in coarse_evals],
        "sensitivity_analysis": list(sensitivity_results),
        "calibration_assessment": calibration_report,
        "test_set_evaluated": False,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def format_threshold_table(evaluations: Sequence[ThresholdEvaluation]) -> str:
    """Format threshold evaluations into a readable comparison table."""
    rows = [
        {
            "Threshold": round(ev.threshold, 2),
            "TP": ev.tp,
            "FP": ev.fp,
            "FN": ev.fn,
            "TN": ev.tn,
            "Precision": round(ev.precision, 4),
            "Recall": round(ev.recall, 4),
            "F1": round(ev.f1, 4),
            "FPR": round(ev.false_positive_rate, 6),
            "Total_Cost": round(ev.total_cost, 2),
            "Avg_Cost": round(ev.avg_cost_per_transaction, 6),
        }
        for ev in evaluations
    ]
    return pd.DataFrame(rows).to_string(index=False)


def run_phase5_threshold_optimization(
    data_path: str | Path = Path("data/raw/creditcard.csv"),
    model_path: str | Path = DEFAULT_PROVISIONAL_MODEL_PATH,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    fp_cost: float = DEFAULT_FP_COST,
    fn_cost: float = DEFAULT_FN_COST,
    save_metadata: bool = True,
) -> dict[str, Any]:
    """Run Phase 5 threshold optimization and cost analysis strictly on validation data."""
    bundle = load_provisional_model_bundle(model_path=model_path)
    prepared = prepare_datasets(file_path=data_path)

    # Access ONLY validation split; never access prepared.X_test, X_test_scaled, or y_test.
    y_val = prepared.y_val
    y_val_proba = predict_positive_probabilities(bundle, prepared.X_val)

    coarse_evals = evaluate_thresholds(
        y_true=y_val,
        y_proba=y_val_proba,
        thresholds=COARSE_THRESHOLDS,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    fine_evals = evaluate_thresholds(
        y_true=y_val,
        y_proba=y_val_proba,
        thresholds=FINE_THRESHOLDS,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    selected_eval = select_optimal_threshold(fine_evals)
    default_eval = evaluate_thresholds(
        y_true=y_val,
        y_proba=y_val_proba,
        thresholds=[DEFAULT_THRESHOLD],
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )[0]

    sensitivity_results = run_cost_sensitivity_analysis(
        y_true=y_val,
        y_proba=y_val_proba,
        thresholds=FINE_THRESHOLDS,
        cost_scenarios=DEFAULT_COST_SCENARIOS,
    )
    calibration_report = assess_probability_calibration(
        y_true=y_val, y_proba=y_val_proba
    )

    metadata_path = (
        save_threshold_metadata(
            bundle=bundle,
            model_path=model_path,
            selected_eval=selected_eval,
            default_eval=default_eval,
            coarse_evals=coarse_evals,
            sensitivity_results=sensitivity_results,
            calibration_report=calibration_report,
            artifacts_dir=artifacts_dir,
        )
        if save_metadata
        else None
    )

    return {
        "bundle_model_name": bundle["model_name"],
        "coarse_evaluations": coarse_evals,
        "selected_evaluation": selected_eval,
        "default_evaluation": default_eval,
        "sensitivity_results": sensitivity_results,
        "calibration_report": calibration_report,
        "metadata_path": metadata_path,
    }


if __name__ == "__main__":
    summary = run_phase5_threshold_optimization()
    print("=== Coarse Validation Threshold Sweep (FP=1, FN=10 hypothetical units) ===")
    print(format_threshold_table(summary["coarse_evaluations"]))
    sel = summary["selected_evaluation"]
    dflt = summary["default_evaluation"]
    print(
        f"\nDefault threshold ({dflt.threshold:.2f}): "
        f"P={dflt.precision:.4f}, R={dflt.recall:.4f}, F1={dflt.f1:.4f}, "
        f"FP={dflt.fp}, FN={dflt.fn}, TotalCost={dflt.total_cost:.2f}"
    )
    print(
        f"Selected threshold ({sel.threshold:.2f}): "
        f"P={sel.precision:.4f}, R={sel.recall:.4f}, F1={sel.f1:.4f}, "
        f"FP={sel.fp}, FN={sel.fn}, TotalCost={sel.total_cost:.2f}"
    )
    print(f"Cost difference: {dflt.total_cost - sel.total_cost:.2f} units")
    print("\n=== Sensitivity Analysis ===")
    print(pd.DataFrame(summary["sensitivity_results"]).to_string(index=False))
    cal = summary["calibration_report"]
    print(
        f"\nCalibration: Brier={cal['brier_score']:.6f}, LogLoss={cal['log_loss']:.6f}, "
        f"CalibrationUsed={cal['calibration_used']}"
    )
    print(f"Saved metadata: {summary['metadata_path']}")
