"""Unit tests for Phase 4 model training, evaluation, and provisional selection."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from fraudshield.data_preprocessing import (
    chronological_train_val_test_split,
    prepare_datasets,
    scale_features,
    separate_features_and_target,
)
from fraudshield.data_validation import EXPECTED_COLUMNS
from fraudshield.model_training import (
    ModelResult,
    build_candidate_models,
    compute_scale_pos_weight,
    evaluate_binary_classifier,
    run_phase4_comparison,
    save_provisional_model,
    select_provisional_model,
    train_and_evaluate_models,
)


def _make_synthetic_dataset(rows: int = 80) -> pd.DataFrame:
    """Create a small linearly separable imbalanced synthetic dataset."""
    rng = np.random.default_rng(7)
    data: dict[str, np.ndarray] = {"Time": np.arange(rows, dtype=float) * 50.0}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=rows)
    data["Amount"] = rng.uniform(1.0, 200.0, size=rows)

    classes = np.zeros(rows, dtype=int)
    # Place positives in train, val, and test segments with distinct V1 signal.
    fraud_indices = [5, 15, 25, 35, 45, 58, 62, 70, 75]
    for idx in fraud_indices:
        classes[idx] = 1
        data["V1"][idx] += 3.5
    data["Class"] = classes
    return pd.DataFrame(data, columns=list(EXPECTED_COLUMNS))


def _prepare_synthetic_splits(rows: int = 80):
    df = _make_synthetic_dataset(rows=rows)
    train_df, val_df, test_df = chronological_train_val_test_split(df)
    X_train, y_train = separate_features_and_target(train_df)
    X_val, y_val = separate_features_and_target(val_df)
    X_test, y_test = separate_features_and_target(test_df)
    X_train_sc, X_val_sc, X_test_sc, scaler = scale_features(X_train, X_val, X_test)
    return (
        X_train,
        X_train_sc,
        y_train,
        X_val,
        X_val_sc,
        y_val,
        X_test,
        X_test_sc,
        y_test,
        scaler,
    )


def test_build_candidate_models_initializes_all_three_with_imbalance_handling() -> None:
    """All three models initialize with expected feature types and training-derived weights."""
    y_train = pd.Series([0, 0, 0, 0, 1])
    candidates = build_candidate_models(
        y_train, random_state=42, rf_estimators=10, xgb_estimators=10
    )

    assert [name for name, _, _ in candidates] == [
        "logistic_regression",
        "random_forest",
        "xgboost",
    ]
    assert [ftype for _, ftype, _ in candidates] == ["scaled", "unscaled", "unscaled"]

    lr_params = candidates[0][2].get_params()
    rf_params = candidates[1][2].get_params()
    xgb_params = candidates[2][2].get_params()

    assert lr_params["class_weight"] == "balanced"
    assert rf_params["class_weight"] == "balanced"
    assert xgb_params["scale_pos_weight"] == pytest.approx(
        compute_scale_pos_weight(y_train)
    )


def test_train_evaluate_and_probability_constraints() -> None:
    """Models train cleanly, output valid probability shapes/bounds, and compute metrics."""
    X_tr, X_tr_sc, y_tr, X_va, X_va_sc, y_va, *_ = _prepare_synthetic_splits()

    results = train_and_evaluate_models(
        X_train_unscaled=X_tr,
        X_train_scaled=X_tr_sc,
        y_train=y_tr,
        X_val_unscaled=X_va,
        X_val_scaled=X_va_sc,
        y_val=y_va,
        random_state=42,
        rf_estimators=10,
        xgb_estimators=10,
    )

    assert len(results) == 3
    for res in results:
        X_eval = X_va_sc if res.feature_type == "scaled" else X_va
        probs = res.model.predict_proba(X_eval)[:, 1]
        assert probs.shape == (len(X_va),)
        assert np.all(np.isfinite(probs))
        assert np.all((probs >= 0.0) & (probs <= 1.0))

        assert 0.0 <= res.roc_auc <= 1.0
        assert 0.0 <= res.pr_auc <= 1.0
        assert 0.0 <= res.precision <= 1.0
        assert 0.0 <= res.recall <= 1.0
        assert 0.0 <= res.f1 <= 1.0
        assert res.training_time_seconds >= 0.0
        assert sum(sum(row) for row in res.confusion_matrix) == len(y_va)


def test_evaluate_binary_classifier_metrics() -> None:
    """evaluate_binary_classifier returns consistent confusion matrix and thresholded scores."""

    class _DummyProbModel:
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            p1 = np.array([0.1, 0.9, 0.8, 0.2])
            return np.column_stack([1.0 - p1, p1])

    X_dummy = pd.DataFrame({"a": [1, 2, 3, 4]})
    y_dummy = np.array([0, 1, 0, 0])
    metrics = evaluate_binary_classifier(
        _DummyProbModel(), X_dummy, y_dummy, threshold=0.5
    )

    # Predictions at 0.5: [0, 1, 1, 0] -> TN=2, FP=1, FN=0, TP=1
    assert metrics["confusion_matrix"] == [[2, 1], [0, 1]]
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)


def test_correct_use_of_scaled_vs_unscaled_features() -> None:
    """Logistic Regression receives scaled features while tree models receive unscaled features."""
    X_tr, X_tr_sc, y_tr, X_va, X_va_sc, y_va, *_ = _prepare_synthetic_splits()

    # Put discriminative signal ONLY on V1 in scaled features, and ONLY on V2 in unscaled features.
    X_tr_unscaled = pd.DataFrame(0.0, index=X_tr.index, columns=X_tr.columns)
    X_va_unscaled = pd.DataFrame(0.0, index=X_va.index, columns=X_va.columns)
    X_tr_unscaled["V2"] = np.where(y_tr == 1, 10.0, -10.0)
    X_va_unscaled["V2"] = np.where(y_va == 1, 10.0, -10.0)

    X_tr_scaled = pd.DataFrame(0.0, index=X_tr_sc.index, columns=X_tr_sc.columns)
    X_va_scaled = pd.DataFrame(0.0, index=X_va_sc.index, columns=X_va_sc.columns)
    X_tr_scaled["V1"] = np.where(y_tr == 1, 2.0, -2.0)
    X_va_scaled["V1"] = np.where(y_va == 1, 2.0, -2.0)

    results = train_and_evaluate_models(
        X_train_unscaled=X_tr_unscaled,
        X_train_scaled=X_tr_scaled,
        y_train=y_tr,
        X_val_unscaled=X_va_unscaled,
        X_val_scaled=X_va_scaled,
        y_val=y_va,
        random_state=42,
        rf_estimators=10,
        xgb_estimators=10,
    )
    by_name = {r.name: r for r in results}

    # Logistic Regression must have learned exclusively from scaled V1 (never unscaled V2).
    lr = by_name["logistic_regression"]
    v1_idx = list(X_tr.columns).index("V1")
    v2_idx = list(X_tr.columns).index("V2")
    lr_preds = lr.model.predict_proba(X_va_scaled)[:, 1]
    assert np.all(np.isfinite(lr_preds))
    assert lr.feature_type == "scaled"
    assert lr.model.coef_[0][v1_idx] > 0.5
    assert lr.model.coef_[0][v2_idx] == pytest.approx(0.0)
    assert lr.roc_auc == pytest.approx(1.0)

    # Random Forest and XGBoost must have learned exclusively from unscaled V2 (never scaled V1).
    for tree_name in ("random_forest", "xgboost"):
        tree_res = by_name[tree_name]
        assert tree_res.feature_type == "unscaled"
        assert tree_res.model.feature_importances_[v2_idx] > 0.9
        assert tree_res.model.feature_importances_[v1_idx] == pytest.approx(0.0)
        assert tree_res.roc_auc == pytest.approx(1.0)


def test_reproducibility_with_fixed_random_seed() -> None:
    """Running training twice with the same random_state produces identical validation probabilities."""
    X_tr, X_tr_sc, y_tr, X_va, X_va_sc, y_va, *_ = _prepare_synthetic_splits()

    res1 = train_and_evaluate_models(
        X_tr,
        X_tr_sc,
        y_tr,
        X_va,
        X_va_sc,
        y_va,
        random_state=42,
        rf_estimators=10,
        xgb_estimators=10,
    )
    res2 = train_and_evaluate_models(
        X_tr,
        X_tr_sc,
        y_tr,
        X_va,
        X_va_sc,
        y_va,
        random_state=42,
        rf_estimators=10,
        xgb_estimators=10,
    )

    for m1, m2 in zip(res1, res2, strict=True):
        X_eval = X_va_sc if m1.feature_type == "scaled" else X_va
        p1 = m1.model.predict_proba(X_eval)[:, 1]
        p2 = m2.model.predict_proba(X_eval)[:, 1]
        assert np.allclose(p1, p2)


def test_run_phase4_comparison_never_touches_test_set(tmp_path: Path) -> None:
    """Model comparison and selection never read or evaluate X_test or y_test."""
    df = _make_synthetic_dataset(rows=80)
    csv_path = tmp_path / "synthetic.csv"
    df.to_csv(csv_path, index=False)

    prepared = prepare_datasets(csv_path)

    # Corrupt test splits inside a mocked return to guarantee they are never accessed.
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
            raise AssertionError("X_test accessed during Phase 4!")

        @property
        def X_test_scaled(self):  # pragma: no cover - must never be called
            raise AssertionError("X_test_scaled accessed during Phase 4!")

        @property
        def y_test(self):  # pragma: no cover - must never be called
            raise AssertionError("y_test accessed during Phase 4!")

    with patch(
        "fraudshield.model_training.prepare_datasets",
        return_value=_PoisonedPrepared(prepared),
    ):
        results, selected, saved_paths = run_phase4_comparison(
            file_path=csv_path,
            artifacts_dir=tmp_path / "artifacts",
            save_selected=True,
        )

    assert len(results) == 3
    assert selected.name in {"logistic_regression", "random_forest", "xgboost"}
    assert saved_paths is not None
    model_path, meta_path = saved_paths
    assert model_path.exists()
    assert meta_path.exists()
    bundle = joblib.load(model_path)
    assert bundle["model_name"] == selected.name


def test_select_provisional_model_prefers_simplicity_when_pr_auc_tied() -> None:
    """When PR-AUC is within simplicity tolerance, simpler model is selected."""
    lr = ModelResult(
        "logistic_regression",
        "scaled",
        None,
        {},
        0.1,
        0.95,
        0.800,
        0.5,
        0.8,
        0.6,
        [[1, 0], [0, 1]],
    )
    xgb = ModelResult(
        "xgboost",
        "unscaled",
        None,
        {},
        1.0,
        0.97,
        0.803,
        0.8,
        0.8,
        0.8,
        [[1, 0], [0, 1]],
    )

    chosen = select_provisional_model([xgb, lr], simplicity_tolerance=0.005)
    assert chosen.name == "logistic_regression"

    xgb_clear_win = ModelResult(
        "xgboost",
        "unscaled",
        None,
        {},
        1.0,
        0.97,
        0.850,
        0.8,
        0.8,
        0.8,
        [[1, 0], [0, 1]],
    )
    chosen2 = select_provisional_model([xgb_clear_win, lr], simplicity_tolerance=0.005)
    assert chosen2.name == "xgboost"


def test_compute_scale_pos_weight_raises_when_no_positives() -> None:
    """Zero positive training samples raise ValueError instead of dividing by zero."""
    with pytest.raises(ValueError, match="0 positive training samples"):
        compute_scale_pos_weight(pd.Series([0, 0, 0, 0]))


def test_select_provisional_model_raises_on_empty_results() -> None:
    """Empty candidate list raises ValueError."""
    with pytest.raises(ValueError, match="No model results"):
        select_provisional_model([])


@pytest.mark.parametrize(
    "bad_probs",
    [
        [0.1, np.nan, 0.8, 0.2],
        [0.1, np.inf, 0.8, 0.2],
        [0.1, -np.inf, 0.8, 0.2],
        [0.1, -0.01, 0.8, 0.2],
        [0.1, 1.01, 0.8, 0.2],
    ],
)
def test_evaluate_binary_classifier_rejects_invalid_probabilities(
    bad_probs: list[float],
) -> None:
    """Non-finite or out-of-range probabilities are rejected with ValueError."""

    class _InvalidProbModel:
        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            p1 = np.array(bad_probs, dtype=float)
            return np.column_stack([1.0 - p1, p1])

    X_dummy = pd.DataFrame({"a": [1, 2, 3, 4]})
    y_dummy = np.array([0, 1, 0, 0])
    with pytest.raises(ValueError, match="Predicted probabilities"):
        evaluate_binary_classifier(_InvalidProbModel(), X_dummy, y_dummy)


def test_save_provisional_model_persists_scaler_for_scaled_model(
    tmp_path: Path,
) -> None:
    """Saving a scaled provisional model includes the training-fitted StandardScaler."""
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
    lr_result = next(r for r in results if r.name == "logistic_regression")

    model_path, meta_path = save_provisional_model(
        lr_result,
        prepared,
        artifacts_dir=tmp_path / "artifacts",
    )

    bundle = joblib.load(model_path)
    assert bundle["model_name"] == "logistic_regression"
    assert bundle["feature_type"] == "scaled"
    assert bundle["scaler"] is not None
    assert np.allclose(bundle["scaler"].mean_, prepared.scaler.mean_)

    X_val_retransformed = pd.DataFrame(
        bundle["scaler"].transform(prepared.X_val),
        columns=bundle["feature_names"],
        index=prepared.X_val.index,
    )
    assert np.allclose(
        bundle["model"].predict_proba(X_val_retransformed)[:, 1],
        lr_result.model.predict_proba(prepared.X_val_scaled)[:, 1],
    )

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["model_name"] == "logistic_regression"
    assert metadata["feature_type"] == "scaled"
    assert metadata["test_set_evaluated"] is False
