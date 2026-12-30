"""Unit tests for Phase 5 threshold optimization, cost modeling, and calibration assessment."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fraudshield.data_preprocessing import prepare_datasets
from fraudshield.data_validation import EXPECTED_COLUMNS
from fraudshield.model_training import save_provisional_model, train_and_evaluate_models
from fraudshield.threshold_optimization import (
    DEFAULT_COST_SCENARIOS,
    ThresholdEvaluation,
    assess_probability_calibration,
    compute_business_cost,
    evaluate_thresholds,
    format_threshold_table,
    load_provisional_model_bundle,
    predict_positive_probabilities,
    run_cost_sensitivity_analysis,
    run_phase5_threshold_optimization,
    select_optimal_threshold,
)


def _make_synthetic_dataset(rows: int = 80) -> pd.DataFrame:
    """Create a small imbalanced synthetic dataset matching FraudShield schema."""
    rng = np.random.default_rng(11)
    data: dict[str, np.ndarray] = {"Time": np.arange(rows, dtype=float) * 40.0}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=rows)
    data["Amount"] = rng.uniform(2.0, 250.0, size=rows)

    classes = np.zeros(rows, dtype=int)
    for idx in [4, 14, 24, 34, 44, 58, 62, 70, 76]:
        classes[idx] = 1
        data["V1"][idx] += 3.5
    data["Class"] = classes
    return pd.DataFrame(data, columns=list(EXPECTED_COLUMNS))


def test_evaluate_thresholds_confusion_matrix_and_metrics() -> None:
    """Threshold evaluation computes exact confusion matrices, precision, recall, and F1."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.10, 0.35, 0.80, 0.25, 0.60, 0.90])

    evals = evaluate_thresholds(
        y_true=y_true,
        y_proba=y_proba,
        thresholds=[0.30, 0.50],
        fp_cost=1.0,
        fn_cost=10.0,
    )

    # At 0.30: preds = [0, 1, 1, 0, 1, 1] -> TP=2, FP=2, FN=1, TN=1
    ev_30 = evals[0]
    assert (ev_30.tp, ev_30.fp, ev_30.fn, ev_30.tn) == (2, 2, 1, 1)
    assert ev_30.precision == pytest.approx(0.5)
    assert ev_30.recall == pytest.approx(2.0 / 3.0)
    assert ev_30.fraud_detection_rate == pytest.approx(2.0 / 3.0)
    assert ev_30.false_positive_rate == pytest.approx(2.0 / 3.0)
    assert ev_30.f1 == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert ev_30.total_cost == pytest.approx(2 * 1.0 + 1 * 10.0)

    # At 0.50: preds = [0, 0, 1, 0, 1, 1] -> TP=2, FP=1, FN=1, TN=2
    ev_50 = evals[1]
    assert (ev_50.tp, ev_50.fp, ev_50.fn, ev_50.tn) == (2, 1, 1, 2)
    assert ev_50.precision == pytest.approx(2.0 / 3.0)
    assert ev_50.recall == pytest.approx(2.0 / 3.0)
    assert ev_50.total_cost == pytest.approx(1 * 1.0 + 1 * 10.0)

    table_str = format_threshold_table(evals)
    assert "0.3" in table_str and "0.5" in table_str


@pytest.mark.parametrize(
    "bad_thresholds",
    [
        [],
        [-0.01],
        [1.01],
        [np.nan],
        [np.inf],
        [0.2, -0.5],
    ],
)
def test_evaluate_thresholds_rejects_invalid_thresholds(
    bad_thresholds: list[float],
) -> None:
    """Empty, non-finite, or out-of-range thresholds raise ValueError."""
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.2, 0.8])

    with pytest.raises(ValueError):
        evaluate_thresholds(y_true, y_proba, thresholds=bad_thresholds)


@pytest.mark.parametrize(
    "bad_proba",
    [
        np.array([0.1, np.nan, 0.3, 0.9]),
        np.array([0.1, np.inf, 0.3, 0.9]),
        np.array([0.1, -np.inf, 0.3, 0.9]),
        np.array([0.1, -0.1, 0.3, 0.9]),
        np.array([0.1, 1.1, 0.3, 0.9]),
    ],
)
def test_evaluate_thresholds_rejects_invalid_probabilities(
    bad_proba: np.ndarray,
) -> None:
    """NaN, infinite, or out-of-[0, 1] probabilities raise ValueError."""
    y_true = np.array([0, 1, 0, 1])

    with pytest.raises(ValueError, match="Predicted probabilities"):
        evaluate_thresholds(y_true, bad_proba, thresholds=[0.5])


def test_evaluate_thresholds_rejects_wrong_dimensions_or_length() -> None:
    """2D probability arrays or length mismatches raise ValueError."""
    y_true = np.array([0, 1, 0, 1])

    with pytest.raises(ValueError, match="Expected 1D arrays"):
        evaluate_thresholds(
            y_true, np.array([[0.9, 0.1], [0.2, 0.8]]), thresholds=[0.5]
        )

    with pytest.raises(ValueError, match="Length mismatch"):
        evaluate_thresholds(y_true, np.array([0.1, 0.9, 0.2]), thresholds=[0.5])


def test_compute_business_cost_and_configurable_weights() -> None:
    """Business-cost formula calculates exact totals, contributions, and per-txn averages."""
    cost_default = compute_business_cost(
        fp=5, fn=9, total_samples=100, fp_cost=1.0, fn_cost=10.0
    )
    assert cost_default["fp_cost_total"] == pytest.approx(5.0)
    assert cost_default["fn_cost_total"] == pytest.approx(90.0)
    assert cost_default["total_cost"] == pytest.approx(95.0)
    assert cost_default["avg_cost_per_transaction"] == pytest.approx(0.95)

    cost_custom = compute_business_cost(
        fp=4, fn=3, total_samples=50, fp_cost=2.5, fn_cost=20.0
    )
    assert cost_custom["fp_cost_total"] == pytest.approx(10.0)
    assert cost_custom["fn_cost_total"] == pytest.approx(60.0)
    assert cost_custom["total_cost"] == pytest.approx(70.0)
    assert cost_custom["avg_cost_per_transaction"] == pytest.approx(1.4)


def test_sensitivity_analysis_evaluates_all_cost_scenarios() -> None:
    """Sensitivity analysis runs every configured FN:FP ratio and responds to weights."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1])
    y_proba = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.20, 0.85])

    results = run_cost_sensitivity_analysis(
        y_true=y_true,
        y_proba=y_proba,
        thresholds=[0.10, 0.20, 0.40, 0.50],
        cost_scenarios=DEFAULT_COST_SCENARIOS,
    )

    assert [r["fn_to_fp_ratio"] for r in results] == ["2:1", "5:1", "10:1", "20:1"]
    # At 2:1, th=0.50 gives FP=0, FN=1 (cost 2) < th=0.20 FP=3, FN=0 (cost 3).
    # At 20:1, catching the 0.20 fraud gives FP=3, FN=0 (cost 3) < th=0.50 (cost 20).
    assert results[0]["optimal_threshold"] == pytest.approx(0.50)
    assert results[-1]["optimal_threshold"] == pytest.approx(0.20)
    assert results[-1]["fn"] == 0


def test_optimal_threshold_selection_and_deterministic_tie_breaking() -> None:
    """Minimum-cost threshold is selected, with deterministic tie-breaking on equal cost."""
    ev_high_cost = ThresholdEvaluation(
        0.50, 5, 90, 0, 5, 1.0, 0.5, 0.67, 0.5, 0.0, 1.0, 10.0, 0.0, 50.0, 50.0, 0.5
    )
    # Two thresholds tie at total_cost=22.0: one has fewer FN (1 vs 2).
    ev_tie_more_fn = ThresholdEvaluation(
        0.40, 8, 88, 2, 2, 0.8, 0.8, 0.8, 0.8, 0.02, 1.0, 10.0, 2.0, 20.0, 22.0, 0.22
    )
    ev_tie_fewer_fn = ThresholdEvaluation(
        0.25,
        9,
        78,
        12,
        1,
        0.43,
        0.9,
        0.58,
        0.9,
        0.13,
        1.0,
        10.0,
        12.0,
        10.0,
        22.0,
        0.22,
    )

    chosen = select_optimal_threshold([ev_high_cost, ev_tie_more_fn, ev_tie_fewer_fn])
    assert chosen.threshold == pytest.approx(0.25)

    # Identical cost, FN, and F1 -> closer to 0.5 wins deterministically regardless of input order.
    ev_a = ThresholdEvaluation(
        0.20, 9, 80, 10, 1, 0.47, 0.9, 0.62, 0.9, 0.11, 1.0, 10.0, 10.0, 10.0, 20.0, 0.2
    )
    ev_b = ThresholdEvaluation(
        0.30, 9, 80, 10, 1, 0.47, 0.9, 0.62, 0.9, 0.11, 1.0, 10.0, 10.0, 10.0, 20.0, 0.2
    )
    assert select_optimal_threshold([ev_a, ev_b]).threshold == pytest.approx(0.30)
    assert select_optimal_threshold([ev_b, ev_a]).threshold == pytest.approx(0.30)


def test_phase5_end_to_end_metadata_persists_without_touching_test_or_phase4_artifact(
    tmp_path: Path,
) -> None:
    """Phase 5 runs on validation only, saves readable metadata, and never touches test data."""
    df = _make_synthetic_dataset(rows=80)
    csv_path = tmp_path / "synthetic.csv"
    df.to_csv(csv_path, index=False)

    prepared = prepare_datasets(csv_path)
    results = train_and_evaluate_models(
        X_train_unscaled=prepared.X_train,
        X_train_scaled=prepared.X_train_scaled,
        y_train=prepared.y_train,
        X_val_unscaled=prepared.X_val,
        X_val_scaled=prepared.X_val_scaled,
        y_val=prepared.y_val,
        random_state=42,
        rf_estimators=10,
        xgb_estimators=10,
    )
    rf_result = next(r for r in results if r.name == "random_forest")

    artifacts_dir = tmp_path / "artifacts"
    model_path, _ = save_provisional_model(
        rf_result, prepared, artifacts_dir=artifacts_dir
    )
    model_mtime_before = model_path.stat().st_mtime_ns
    model_bytes_before = model_path.read_bytes()

    class _PoisonedPrepared:
        def __init__(self, base):
            self.X_train = base.X_train
            self.y_train = base.y_train
            self.X_val = base.X_val
            self.y_val = base.y_val
            self.X_train_scaled = base.X_train_scaled
            self.X_val_scaled = base.X_val_scaled
            self.scaler = base.scaler
            self.summary = base.summary

        @property
        def X_test(self):  # pragma: no cover - must never be called
            raise AssertionError("X_test accessed during Phase 5!")

        @property
        def X_test_scaled(self):  # pragma: no cover - must never be called
            raise AssertionError("X_test_scaled accessed during Phase 5!")

        @property
        def y_test(self):  # pragma: no cover - must never be called
            raise AssertionError("y_test accessed during Phase 5!")

    with patch(
        "fraudshield.threshold_optimization.prepare_datasets",
        return_value=_PoisonedPrepared(prepared),
    ):
        summary = run_phase5_threshold_optimization(
            data_path=csv_path,
            model_path=model_path,
            artifacts_dir=artifacts_dir,
            fp_cost=1.0,
            fn_cost=10.0,
            save_metadata=True,
        )

    # Phase 4 model file must remain untouched.
    assert model_path.stat().st_mtime_ns == model_mtime_before
    assert model_path.read_bytes() == model_bytes_before

    meta_path = summary["metadata_path"]
    assert meta_path is not None and meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    assert meta["model_name"] == "random_forest"
    assert meta["default_threshold"] == pytest.approx(0.5)
    assert meta["selected_threshold"] == pytest.approx(
        summary["selected_evaluation"].threshold
    )
    assert meta["cost_assumptions"]["fp_cost_unit"] == pytest.approx(1.0)
    assert meta["cost_assumptions"]["fn_cost_unit"] == pytest.approx(10.0)
    assert meta["cost_assumptions"]["is_hypothetical"] is True
    assert meta["calibration_assessment"]["calibration_used"] is False
    assert meta["test_set_evaluated"] is False
    assert (
        meta["cost_comparison"]["selected_total_cost"]
        <= meta["cost_comparison"]["default_total_cost"]
    )
    assert len(meta["sensitivity_analysis"]) == 4


def test_real_provisional_model_artifact_and_calibration_helper(tmp_path: Path) -> None:
    """Verify existing Phase 4 bundle loads cleanly and predict/calibration helpers work."""
    real_bundle_path = Path("artifacts/provisional_model.joblib")
    if real_bundle_path.exists():
        bundle = load_provisional_model_bundle(real_bundle_path)
        assert bundle["model_name"] == "random_forest"
        assert bundle["feature_type"] == "unscaled"
        assert len(bundle["feature_names"]) == 30

    df = _make_synthetic_dataset(rows=80)
    csv_path = tmp_path / "syn.csv"
    df.to_csv(csv_path, index=False)
    prepared = prepare_datasets(csv_path)
    results = train_and_evaluate_models(
        prepared.X_train,
        prepared.X_train_scaled,
        prepared.y_train,
        prepared.X_val,
        prepared.X_val_scaled,
        prepared.y_val,
        rf_estimators=10,
        xgb_estimators=10,
    )
    lr_res = next(r for r in results if r.name == "logistic_regression")
    lr_path, _ = save_provisional_model(
        lr_res, prepared, artifacts_dir=tmp_path / "lr_art"
    )
    lr_bundle = load_provisional_model_bundle(lr_path)
    probs = predict_positive_probabilities(lr_bundle, prepared.X_val)
    assert probs.shape == (len(prepared.X_val),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    cal = assess_probability_calibration(prepared.y_val, probs, n_bins=5)
    assert cal["brier_score"] >= 0.0
    assert cal["log_loss"] >= 0.0
    assert cal["calibration_used"] is False
    assert len(cal["bins"]) == 5
