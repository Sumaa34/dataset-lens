from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a DataFrame with strict validation."""
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
    if file_path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a .csv file, got '{file_path.suffix}'")

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"CSV file is completely empty: {file_path}") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Failed to parse CSV file '{file_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"CSV file has headers but 0 data rows: {file_path}")

    return df


def inspect_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute shape, duplicate count, column stats, and ML sanity warnings."""
    n_rows, n_cols = df.shape
    column_details: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]

        if pd.api.types.is_bool_dtype(series):
            kind = "categorical"
        elif pd.api.types.is_numeric_dtype(series):
            kind = "numeric"
        else:
            kind = "categorical"

        missing_count = int(series.isna().sum())
        missing_pct = round(float(series.isna().mean() * 100), 2)
        unique_count = int(series.nunique(dropna=True))

        warnings: list[str] = []
        if missing_pct >= 50.0:
            warnings.append("high_missing")
        if n_rows > 1 and unique_count == n_rows:
            warnings.append("all_unique (possible ID)")
        if unique_count <= 1:
            warnings.append("constant (zero variance)")

        column_details.append(
            {
                "name": str(col),
                "dtype": str(series.dtype),
                "kind": kind,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
                "warnings": warnings,
            }
        )

    return {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_details": column_details,
    }


def format_inspection_report(summary: dict[str, Any], source: str | Path) -> str:
    """Format an inspection summary dictionary into a readable terminal report."""
    lines = [
        f"Dataset Report: {source}",
        "-" * 60,
        f"Rows: {summary['rows']} | Columns: {summary['columns']} | "
        f"Duplicate rows: {summary['duplicate_rows']}",
        "",
        f"{'Column':<20} {'Kind':<13} {'Missing':<14} {'Unique':<8} Warnings",
        "-" * 60,
    ]

    for col in summary["column_details"]:
        missing_str = f"{col['missing_count']} ({col['missing_pct']}%)"
        warn_str = ", ".join(col["warnings"]) if col["warnings"] else "-"
        lines.append(
            f"{col['name']:<20} {col['kind']:<13} {missing_str:<14} "
            f"{col['unique_count']:<8} {warn_str}"
        )

    return "\n".join(lines)