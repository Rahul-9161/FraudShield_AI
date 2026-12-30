"""Leakage-safe chronological splitting and numerical preprocessing for FraudShield AI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fraudshield.data_validation import (
    EXPECTED_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    check_data_quality,
    load_dataset,
    validate_schema,
    validate_target,
)


@dataclass(frozen=True)
class PreparedDatasets:
    """Container holding unscaled splits, scaled splits, fitted scaler, and summary stats."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    X_train_scaled: pd.DataFrame
    X_val_scaled: pd.DataFrame
    X_test_scaled: pd.DataFrame
    scaler: StandardScaler
    summary: dict[str, Any]


def verify_preprocessing_readiness(df: pd.DataFrame) -> dict[str, Any]:
    """Validate schema, target integrity, and absence of missing/infinite/non-numeric data."""
    schema_report = validate_schema(df, expected_columns=EXPECTED_COLUMNS)
    if schema_report["non_numeric_columns"]:
        raise ValueError(
            "Cannot preprocess non-numeric columns: "
            f"{schema_report['non_numeric_columns']}"
        )

    target_report = validate_target(df, target_col=TARGET_COLUMN)
    quality_report = check_data_quality(df)

    if quality_report["total_missing_values"] > 0:
        raise ValueError(
            "Unexpected missing values found before preprocessing: "
            f"{quality_report['total_missing_values']} across "
            f"{quality_report['missing_by_column']}. "
            "Resolve explicitly instead of silently dropping or imputing."
        )

    if quality_report["total_infinite_values"] > 0:
        raise ValueError(
            "Unexpected infinite values found before preprocessing: "
            f"{quality_report['total_infinite_values']} across "
            f"{quality_report['infinite_by_column']}."
        )

    return {
        "schema": schema_report,
        "target": target_report,
        "quality": quality_report,
    }


def chronological_train_val_test_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    time_col: str = TIME_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset chronologically while keeping equal-timestamp groups intact."""
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Split ratios must all be strictly positive.")
    if not math.isclose(train_ratio + val_ratio + test_ratio, 1.0, rel_tol=1e-6):
        raise ValueError(
            "Split ratios must sum to 1.0; got "
            f"{train_ratio + val_ratio + test_ratio:.6f}."
        )
    if time_col not in df.columns:
        raise ValueError(f"Time column '{time_col}' not found in dataset.")
    if df[time_col].isna().any() or not np.all(np.isfinite(df[time_col].to_numpy())):
        raise ValueError(
            f"Time column '{time_col}' contains missing or non-finite values."
        )

    n_rows = len(df)
    if n_rows < 3:
        raise ValueError(f"At least 3 rows are required to split; got {n_rows}.")

    # Preserve original row order when already sorted; use stable sort otherwise.
    ordered_df = (
        df
        if df[time_col].is_monotonic_increasing
        else df.sort_values(time_col, kind="mergesort")
    )

    raw_train_end = int(n_rows * train_ratio)
    raw_val_end = int(n_rows * (train_ratio + val_ratio))
    if raw_train_end <= 0 or raw_val_end <= raw_train_end or raw_val_end >= n_rows:
        raise ValueError(f"Split ratios produce empty initial slice for {n_rows} rows.")

    time_values = ordered_df[time_col].to_numpy()
    # Snap boundaries to the end of any equal-timestamp block so identical Time values stay together.
    train_end = int(
        np.searchsorted(time_values, time_values[raw_train_end - 1], side="right")
    )
    val_end = int(
        np.searchsorted(time_values, time_values[raw_val_end - 1], side="right")
    )

    if train_end <= 0 or val_end <= train_end or val_end >= n_rows:
        raise ValueError(
            "Timestamp-snapped chronological split resulted in an empty split "
            f"(train_end={train_end}, val_end={val_end}, n_rows={n_rows})."
        )

    train_df = ordered_df.iloc[:train_end].copy()
    val_df = ordered_df.iloc[train_end:val_end].copy()
    test_df = ordered_df.iloc[val_end:].copy()

    return train_df, val_df, test_df


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features from target while preserving column order and index alignment."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()

    if target_col in X.columns:
        raise ValueError(f"Target column '{target_col}' leaked into feature matrix.")
    if not X.index.equals(y.index):
        raise ValueError("Feature and target indices are not aligned.")

    return X, y


def scale_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Fit StandardScaler strictly on training features and transform all splits."""
    train_cols = list(X_train.columns)
    if list(X_val.columns) != train_cols or list(X_test.columns) != train_cols:
        raise ValueError(
            "Feature columns and ordering must match across train, val, and test."
        )

    for split_name, frame in [
        ("train", X_train),
        ("validation", X_val),
        ("test", X_test),
    ]:
        if frame.isna().any().any():
            raise ValueError(
                f"Missing values found in {split_name} features prior to scaling."
            )
        if not np.all(np.isfinite(frame.to_numpy())):
            raise ValueError(
                f"Infinite values found in {split_name} features prior to scaling."
            )

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=train_cols,
        index=X_train.index,
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val),
        columns=train_cols,
        index=X_val.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=train_cols,
        index=X_test.index,
    )

    for split_name, frame in [
        ("train", X_train_scaled),
        ("validation", X_val_scaled),
        ("test", X_test_scaled),
    ]:
        if not np.all(np.isfinite(frame.to_numpy())):
            raise ValueError(
                f"Non-finite values detected in scaled {split_name} features."
            )

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def _summarize_split(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    time_col: str = TIME_COLUMN,
) -> dict[str, Any]:
    """Compute row count, fraud count, fraud percentage, and timestamp bounds for one split."""
    n_rows = int(len(X))
    fraud_count = int((y == 1).sum())
    legitimate_count = int((y == 0).sum())
    fraud_pct = (fraud_count / n_rows) * 100.0 if n_rows > 0 else 0.0
    return {
        "name": name,
        "rows": n_rows,
        "legitimate_count": legitimate_count,
        "fraud_count": fraud_count,
        "fraud_percentage": fraud_pct,
        "time_min": float(X[time_col].min()),
        "time_max": float(X[time_col].max()),
        "duplicate_rows_within_split": int(
            pd.concat([X, y], axis=1).duplicated().sum()
        ),
    }


def prepare_datasets(
    file_path: str | Path = Path("data/raw/creditcard.csv"),
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> PreparedDatasets:
    """Load, validate, chronologically split, separate, and scale datasets without leakage."""
    df = load_dataset(file_path)
    readiness = verify_preprocessing_readiness(df)

    train_df, val_df, test_df = chronological_train_val_test_split(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        time_col=TIME_COLUMN,
    )

    X_train, y_train = separate_features_and_target(train_df, target_col=TARGET_COLUMN)
    X_val, y_val = separate_features_and_target(val_df, target_col=TARGET_COLUMN)
    X_test, y_test = separate_features_and_target(test_df, target_col=TARGET_COLUMN)

    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train,
        X_val,
        X_test,
    )

    n_samples_seen = (
        int(scaler.n_samples_seen_)
        if np.ndim(scaler.n_samples_seen_) == 0
        else int(scaler.n_samples_seen_[0])
    )
    summary = {
        "file_path": str(file_path),
        "total_rows": int(len(df)),
        "feature_count": int(X_train.shape[1]),
        "feature_names": list(X_train.columns),
        "duplicate_policy": "retain_all_original_rows",
        "total_exact_duplicates": readiness["quality"]["duplicate_row_count"],
        "splits": {
            "train": _summarize_split("train", X_train, y_train),
            "validation": _summarize_split("validation", X_val, y_val),
            "test": _summarize_split("test", X_test, y_test),
        },
        "scaler_n_samples_seen": n_samples_seen,
    }

    return PreparedDatasets(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        X_train_scaled=X_train_scaled,
        X_val_scaled=X_val_scaled,
        X_test_scaled=X_test_scaled,
        scaler=scaler,
        summary=summary,
    )


def format_preprocessing_summary(prepared: PreparedDatasets) -> str:
    """Format a human-readable summary of split counts, boundaries, and scaling."""
    s = prepared.summary
    lines = [
        f"Dataset: {s['file_path']}",
        f"Total rows preserved: {s['total_rows']} (exact duplicates kept: {s['total_exact_duplicates']})",
        f"Feature count: {s['feature_count']} (target '{TARGET_COLUMN}' excluded)",
        f"Scaler samples seen during fit (train only): {s['scaler_n_samples_seen']}",
        "Splits:",
    ]
    for key in ("train", "validation", "test"):
        sp = s["splits"][key]
        lines.append(
            f"  - {sp['name']}: {sp['rows']} rows | "
            f"frauds={sp['fraud_count']} ({sp['fraud_percentage']:.4f}%) | "
            f"Time=[{sp['time_min']:.0f}, {sp['time_max']:.0f}] | "
            f"within-split dups={sp['duplicate_rows_within_split']}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    result = prepare_datasets()
    print(format_preprocessing_summary(result))
