"""Unit tests for chronological splitting and leakage-safe preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudshield.data_preprocessing import (
    chronological_train_val_test_split,
    format_preprocessing_summary,
    prepare_datasets,
    scale_features,
    separate_features_and_target,
    verify_preprocessing_readiness,
)
from fraudshield.data_validation import EXPECTED_COLUMNS


def _make_synthetic_dataset(
    rows: int = 20,
    timestamps: list[float] | None = None,
) -> pd.DataFrame:
    """Create a small valid synthetic dataset matching the FraudShield schema."""
    rng = np.random.default_rng(123)
    time_vals = (
        np.array(timestamps, dtype=float)
        if timestamps is not None
        else np.arange(rows, dtype=float) * 100.0
    )
    data: dict[str, np.ndarray] = {"Time": time_vals}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=len(time_vals))
    data["Amount"] = np.linspace(5.0, 500.0, len(time_vals))
    classes = np.zeros(len(time_vals), dtype=int)
    classes[1] = 1
    classes[-2] = 1
    data["Class"] = classes
    return pd.DataFrame(data, columns=list(EXPECTED_COLUMNS))


def test_chronological_split_order_boundaries_and_completeness() -> None:
    """Splits are chronological, contiguous, non-overlapping, and complete."""
    df = _make_synthetic_dataset(rows=20)
    train_df, val_df, test_df = chronological_train_val_test_split(df)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert train_df["Time"].max() < val_df["Time"].min()
    assert val_df["Time"].max() < test_df["Time"].min()

    combined_idx = train_df.index.append(val_df.index).append(test_df.index)
    assert combined_idx.nunique() == len(df)
    assert combined_idx.is_monotonic_increasing


def test_chronological_split_never_divides_equal_timestamps() -> None:
    """Equal timestamps at raw cut boundaries stay together in the same split."""
    # With 20 rows and 70/15/15: raw_train_end=14 hits Time=1300 (indices 13..15),
    # and raw_val_end=17 hits Time=1700 (indices 16..17).
    timestamps = (
        [i * 100 for i in range(13)] + [1300, 1300, 1300] + [1700, 1700, 1800, 1900]
    )
    df = _make_synthetic_dataset(timestamps=timestamps)

    train_df, val_df, test_df = chronological_train_val_test_split(df)

    assert (train_df["Time"] == 1300).sum() == 3
    assert (val_df["Time"] == 1300).sum() == 0
    assert (val_df["Time"] == 1700).sum() == 2
    assert (test_df["Time"] == 1700).sum() == 0
    assert train_df["Time"].max() < val_df["Time"].min() < test_df["Time"].min()
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_chronological_split_sorts_unsorted_input_stably() -> None:
    """Unsorted input is stably sorted by Time without dropping or duplicating rows."""
    df = _make_synthetic_dataset(
        timestamps=[300, 100, 200, 400, 500, 600, 700, 800, 900, 1000]
    )
    train_df, val_df, test_df = chronological_train_val_test_split(df)

    assert train_df["Time"].is_monotonic_increasing
    assert val_df["Time"].is_monotonic_increasing
    assert test_df["Time"].is_monotonic_increasing
    assert train_df["Time"].max() < val_df["Time"].min() < test_df["Time"].min()
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_separate_features_and_target_excludes_class_and_aligns() -> None:
    """Target 'Class' is excluded from X while preserving Time, V1-V28, Amount, and alignment."""
    df = _make_synthetic_dataset(rows=10)
    X, y = separate_features_and_target(df)

    assert "Class" not in X.columns
    assert list(X.columns) == ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
    assert X.index.equals(y.index)
    assert y.equals(df["Class"])


def test_duplicates_are_preserved_across_preprocessing(tmp_path: Path) -> None:
    """Exact duplicate rows are retained in full without silent removal."""
    df = _make_synthetic_dataset(rows=10)
    df_with_dup = pd.concat([df.iloc[[0]], df], ignore_index=True)
    df_with_dup = df_with_dup.sort_values("Time", kind="mergesort").reset_index(
        drop=True
    )
    csv_path = tmp_path / "with_dup.csv"
    df_with_dup.to_csv(csv_path, index=False)

    prepared = prepare_datasets(csv_path)

    total_split_rows = (
        len(prepared.X_train) + len(prepared.X_val) + len(prepared.X_test)
    )
    assert total_split_rows == len(df_with_dup)
    assert prepared.summary["duplicate_policy"] == "retain_all_original_rows"
    assert prepared.summary["total_exact_duplicates"] == 1
    assert prepared.summary["splits"]["train"]["duplicate_rows_within_split"] == 1


def test_scaler_fitted_only_on_training_data_and_preserves_schema() -> None:
    """StandardScaler learns statistics solely from X_train and transforms val/test consistently."""
    df = _make_synthetic_dataset(rows=20)
    # Give validation and test much larger Amounts to verify scaler does NOT fit on them.
    df.loc[14:, "Amount"] = 10_000.0

    train_df, val_df, test_df = chronological_train_val_test_split(df)
    X_train, _ = separate_features_and_target(train_df)
    X_val, _ = separate_features_and_target(val_df)
    X_test, _ = separate_features_and_target(test_df)

    X_train_sc, X_val_sc, X_test_sc, scaler = scale_features(X_train, X_val, X_test)

    # Scaler mean and scale must match X_train alone, not the combined dataset.
    assert int(scaler.n_samples_seen_) == len(X_train)
    assert np.allclose(scaler.mean_, X_train.mean().to_numpy())
    assert np.allclose(scaler.scale_, X_train.std(ddof=0).to_numpy())

    # Validation/test transformed means should NOT be zero because train distribution differs.
    assert abs(X_val_sc["Amount"].mean()) > 10.0
    assert abs(X_test_sc["Amount"].mean()) > 10.0

    # Column ordering, names, indices, and finiteness are preserved.
    for split_orig, split_sc in [
        (X_train, X_train_sc),
        (X_val, X_val_sc),
        (X_test, X_test_sc),
    ]:
        assert list(split_sc.columns) == list(split_orig.columns)
        assert split_sc.index.equals(split_orig.index)
        assert np.all(np.isfinite(split_sc.to_numpy()))


def test_prepare_datasets_end_to_end_and_summary(tmp_path: Path) -> None:
    """End-to-end prepare_datasets produces unscaled + scaled splits and readable summary."""
    df = _make_synthetic_dataset(rows=20)
    csv_path = tmp_path / "synthetic.csv"
    df.to_csv(csv_path, index=False)

    prepared = prepare_datasets(csv_path)
    summary_text = format_preprocessing_summary(prepared)

    assert prepared.summary["scaler_n_samples_seen"] == len(prepared.X_train)
    assert "Class" not in prepared.X_train.columns
    assert "Class" not in prepared.X_train_scaled.columns
    assert prepared.y_train.isin([0, 1]).all()
    assert "Total rows preserved: 20" in summary_text


def test_verify_preprocessing_readiness_rejects_missing_and_infinite() -> None:
    """Unexpected missing or infinite values raise ValueError instead of silent imputation."""
    df_nan = _make_synthetic_dataset(rows=10)
    df_nan.loc[0, "V1"] = np.nan
    with pytest.raises(ValueError, match="Unexpected missing values"):
        verify_preprocessing_readiness(df_nan)

    df_inf = _make_synthetic_dataset(rows=10)
    df_inf.loc[0, "Amount"] = np.inf
    with pytest.raises(ValueError, match="Unexpected infinite values"):
        verify_preprocessing_readiness(df_inf)
