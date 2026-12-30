"""Dataset validation utilities for FraudShield AI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN = "Class"
AMOUNT_COLUMN = "Amount"
TIME_COLUMN = "Time"
VALID_TARGET_VALUES = {0, 1}
EXPECTED_COLUMNS: tuple[str, ...] = (
    "Time",
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "Class",
)


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset from disk after verifying file existence and readability."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV file {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Unable to read dataset file {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset contains 0 rows: {path}")

    return df


def validate_schema(
    df: pd.DataFrame,
    expected_columns: Sequence[str] = EXPECTED_COLUMNS,
    target_col: str = TARGET_COLUMN,
) -> dict[str, Any]:
    """Validate row/column counts, column names, target presence, and data types."""
    columns = list(df.columns)
    if target_col not in columns:
        raise ValueError(
            f"Missing required target column '{target_col}'. Found columns: {columns}"
        )

    expected_set = set(expected_columns)
    actual_set = set(columns)
    missing_columns = [col for col in expected_columns if col not in actual_set]
    unexpected_columns = [col for col in columns if col not in expected_set]

    if missing_columns or unexpected_columns:
        raise ValueError(
            "Dataset columns do not match expected schema. "
            f"Missing: {missing_columns}; Unexpected: {unexpected_columns}."
        )

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    non_numeric_columns = [
        col for col in columns if not pd.api.types.is_numeric_dtype(df[col])
    ]

    return {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": columns,
        "dtypes": dtypes,
        "non_numeric_columns": non_numeric_columns,
    }


def validate_target(
    df: pd.DataFrame, target_col: str = TARGET_COLUMN
) -> dict[str, Any]:
    """Validate target values (0 and 1) and compute class distribution metrics."""
    if target_col not in df.columns:
        raise ValueError(f"Missing required target column '{target_col}'.")

    target_series = df[target_col]
    if target_series.isna().any():
        missing_count = int(target_series.isna().sum())
        raise ValueError(
            f"Target column '{target_col}' contains {missing_count} missing value(s)."
        )

    if pd.api.types.is_bool_dtype(target_series) or not pd.api.types.is_numeric_dtype(
        target_series
    ):
        unique_vals = sorted(map(str, target_series.unique().tolist()))
        raise ValueError(
            f"Target column '{target_col}' must be numeric integer values 0 and 1. "
            f"Found values: {unique_vals}"
        )

    # Reject non-integer numeric values like 0.5 or inf before converting to int.
    values = target_series.to_numpy()
    if not np.all(np.isfinite(values)) or not np.all(np.equal(np.mod(values, 1), 0)):
        invalid_vals = sorted(set(values.tolist()) - VALID_TARGET_VALUES)
        raise ValueError(
            f"Target column '{target_col}' contains non-integer or non-finite values: {invalid_vals}"
        )

    int_values = target_series.astype(int)
    unique_values = set(int_values.unique().tolist())
    invalid_values = sorted(unique_values - VALID_TARGET_VALUES)
    if invalid_values:
        raise ValueError(
            f"Target column '{target_col}' contains invalid values {invalid_values}. "
            f"Expected only {sorted(VALID_TARGET_VALUES)}."
        )

    counts = int_values.value_counts().to_dict()
    legitimate_count = int(counts.get(0, 0))
    fraud_count = int(counts.get(1, 0))
    total_count = len(int_values)

    fraud_percentage = (fraud_count / total_count) * 100.0 if total_count > 0 else 0.0
    imbalance_ratio = (
        legitimate_count / fraud_count if fraud_count > 0 else float("inf")
    )

    return {
        "class_distribution": {0: legitimate_count, 1: fraud_count},
        "legitimate_count": legitimate_count,
        "fraud_count": fraud_count,
        "fraud_percentage": fraud_percentage,
        "imbalance_ratio": imbalance_ratio,
    }


def check_data_quality(
    df: pd.DataFrame,
    amount_col: str = AMOUNT_COLUMN,
) -> dict[str, Any]:
    """Inspect missing values, duplicates, infinite values, and negative amounts."""
    missing_series = df.isna().sum()
    missing_by_column = {
        col: int(count) for col, count in missing_series.items() if count > 0
    }
    total_missing_values = int(missing_series.sum())

    duplicate_row_count = int(df.duplicated().sum())

    numeric_df = df.select_dtypes(include=[np.number])
    infinite_by_column: dict[str, int] = {}
    for col in numeric_df.columns:
        inf_count = int(np.isinf(numeric_df[col].to_numpy()).sum())
        if inf_count > 0:
            infinite_by_column[col] = inf_count
    total_infinite_values = sum(infinite_by_column.values())

    negative_amount_count = 0
    if amount_col in df.columns and pd.api.types.is_numeric_dtype(df[amount_col]):
        negative_amount_count = int((df[amount_col] < 0).sum())

    return {
        "total_missing_values": total_missing_values,
        "missing_by_column": missing_by_column,
        "duplicate_row_count": duplicate_row_count,
        "total_infinite_values": total_infinite_values,
        "infinite_by_column": infinite_by_column,
        "negative_amount_count": negative_amount_count,
    }


def validate_dataset(
    file_path: str | Path,
    expected_columns: Sequence[str] = EXPECTED_COLUMNS,
) -> dict[str, Any]:
    """Run all structural, target, and data-quality checks without mutating data."""
    df = load_dataset(file_path)
    schema_report = validate_schema(df, expected_columns=expected_columns)
    target_report = validate_target(df)
    quality_report = check_data_quality(df)

    findings: list[str] = []
    if schema_report["non_numeric_columns"]:
        findings.append(
            f"Non-numeric columns detected: {schema_report['non_numeric_columns']}"
        )
    if quality_report["total_missing_values"] > 0:
        findings.append(
            f"Missing values detected: {quality_report['total_missing_values']} "
            f"across {quality_report['missing_by_column']}"
        )
    if quality_report["duplicate_row_count"] > 0:
        findings.append(
            f"Duplicate rows detected: {quality_report['duplicate_row_count']}"
        )
    if quality_report["total_infinite_values"] > 0:
        findings.append(
            f"Infinite values detected: {quality_report['total_infinite_values']} "
            f"across {quality_report['infinite_by_column']}"
        )
    if quality_report["negative_amount_count"] > 0:
        findings.append(
            f"Negative '{AMOUNT_COLUMN}' values detected: "
            f"{quality_report['negative_amount_count']}"
        )

    return {
        "file_path": str(file_path),
        **schema_report,
        **target_report,
        **quality_report,
        "findings": findings,
        "is_clean": len(findings) == 0,
    }


def format_validation_report(report: dict[str, Any]) -> str:
    """Format a validation report dictionary into a readable multi-line summary."""
    lines = [
        f"Dataset: {report['file_path']}",
        f"Shape: {report['row_count']} rows x {report['column_count']} columns",
        f"Legitimate (0): {report['legitimate_count']}",
        f"Fraudulent (1): {report['fraud_count']}",
        f"Fraud percentage: {report['fraud_percentage']:.4f}%",
        f"Imbalance ratio (legit:fraud): {report['imbalance_ratio']:.2f}:1",
        f"Missing values: {report['total_missing_values']}",
        f"Duplicate rows: {report['duplicate_row_count']}",
        f"Infinite values: {report['total_infinite_values']}",
        f"Negative Amount values: {report['negative_amount_count']}",
        f"Non-numeric columns: {report['non_numeric_columns']}",
        f"Clean dataset (no quality warnings): {report['is_clean']}",
    ]
    if report["findings"]:
        lines.append("Findings:")
        lines.extend(f"  - {item}" for item in report["findings"])
    return "\n".join(lines)


if __name__ == "__main__":
    default_path = Path("data/raw/creditcard.csv")
    validation_report = validate_dataset(default_path)
    print(format_validation_report(validation_report))
