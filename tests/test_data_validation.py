"""Unit tests for dataset validation utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraudshield.data_validation import (
    EXPECTED_COLUMNS,
    format_validation_report,
    validate_dataset,
)


def _make_valid_dataframe(rows: int = 6) -> pd.DataFrame:
    """Create a minimal valid DataFrame matching the credit card dataset schema."""
    rng = np.random.default_rng(42)
    data: dict[str, np.ndarray] = {
        "Time": np.arange(rows, dtype=float) * 10.0,
    }
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=rows)
    data["Amount"] = np.linspace(1.0, 100.0, rows)
    classes = np.zeros(rows, dtype=int)
    classes[-1] = 1
    data["Class"] = classes
    return pd.DataFrame(data, columns=list(EXPECTED_COLUMNS))


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False)
    return path


def test_validate_dataset_valid(tmp_path: Path) -> None:
    """Valid dataset returns accurate counts and clean quality status."""
    csv_path = _write_csv(_make_valid_dataframe(rows=10), tmp_path / "valid.csv")

    report = validate_dataset(csv_path)

    assert report["row_count"] == 10
    assert report["column_count"] == 31
    assert report["legitimate_count"] == 9
    assert report["fraud_count"] == 1
    assert report["fraud_percentage"] == pytest.approx(10.0)
    assert report["imbalance_ratio"] == pytest.approx(9.0)
    assert report["total_missing_values"] == 0
    assert report["duplicate_row_count"] == 0
    assert report["total_infinite_values"] == 0
    assert report["negative_amount_count"] == 0
    assert report["is_clean"] is True
    assert report["findings"] == []

    summary = format_validation_report(report)
    assert "Shape: 10 rows x 31 columns" in summary


def test_validate_dataset_missing_file(tmp_path: Path) -> None:
    """Missing dataset file raises FileNotFoundError."""
    missing_path = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        validate_dataset(missing_path)


def test_validate_dataset_empty_file(tmp_path: Path) -> None:
    """Empty CSV file raises ValueError."""
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        validate_dataset(empty_path)


def test_validate_dataset_missing_target_column(tmp_path: Path) -> None:
    """Dataset missing the target column raises ValueError."""
    df = _make_valid_dataframe().drop(columns=["Class"])
    csv_path = _write_csv(df, tmp_path / "missing_target.csv")

    with pytest.raises(ValueError, match="Missing required target column 'Class'"):
        validate_dataset(csv_path)


def test_validate_dataset_invalid_target_values(tmp_path: Path) -> None:
    """Target values outside {0, 1} raise ValueError."""
    df = _make_valid_dataframe()
    df.loc[0, "Class"] = 2
    csv_path = _write_csv(df, tmp_path / "invalid_target.csv")

    with pytest.raises(ValueError, match="invalid values"):
        validate_dataset(csv_path)


def test_validate_dataset_missing_target_value_raises(tmp_path: Path) -> None:
    """Missing value inside the target column raises ValueError."""
    df = _make_valid_dataframe()
    df.loc[0, "Class"] = np.nan
    csv_path = _write_csv(df, tmp_path / "nan_target.csv")

    with pytest.raises(ValueError, match="missing value"):
        validate_dataset(csv_path)


def test_validate_dataset_reports_missing_values(tmp_path: Path) -> None:
    """Missing feature values are reported accurately without mutating data."""
    df = _make_valid_dataframe()
    df.loc[0, "V1"] = np.nan
    df.loc[1, "Amount"] = np.nan
    csv_path = _write_csv(df, tmp_path / "missing_features.csv")

    report = validate_dataset(csv_path)

    assert report["total_missing_values"] == 2
    assert report["missing_by_column"] == {"V1": 1, "Amount": 1}
    assert report["is_clean"] is False
    assert any("Missing values detected" in item for item in report["findings"])


def test_validate_dataset_reports_duplicate_rows(tmp_path: Path) -> None:
    """Duplicate rows are counted and reported without silent removal."""
    df = _make_valid_dataframe(rows=5)
    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    csv_path = _write_csv(df_with_dup, tmp_path / "duplicates.csv")

    report = validate_dataset(csv_path)

    assert report["row_count"] == 6
    assert report["duplicate_row_count"] == 1
    assert report["is_clean"] is False
    assert any("Duplicate rows detected: 1" in item for item in report["findings"])


def test_validate_dataset_reports_infinite_and_negative_amount(tmp_path: Path) -> None:
    """Infinite values and negative Amount entries are detected and reported."""
    df = _make_valid_dataframe(rows=5)
    df.loc[0, "V2"] = np.inf
    df.loc[1, "Amount"] = -15.5
    csv_path = _write_csv(df, tmp_path / "inf_and_neg.csv")

    report = validate_dataset(csv_path)

    assert report["total_infinite_values"] == 1
    assert report["infinite_by_column"] == {"V2": 1}
    assert report["negative_amount_count"] == 1
    assert report["is_clean"] is False


def test_validate_dataset_rejects_boolean_target(tmp_path: Path) -> None:
    """Boolean target values are rejected instead of coerced to 0/1."""
    df = _make_valid_dataframe(rows=4)
    df["Class"] = [False, False, True, False]
    csv_path = _write_csv(df, tmp_path / "bool_target.csv")

    with pytest.raises(ValueError, match="numeric integer values 0 and 1"):
        validate_dataset(csv_path)
