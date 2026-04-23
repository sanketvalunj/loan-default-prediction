"""Load and clean raw data for loan default prediction.

This module produces a *model-ready* (numeric) dataset at:
`data/processed/clean_data.csv`.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from paths import get_project_root

_PROJECT_ROOT = get_project_root()
DEFAULT_RAW_PATH = _PROJECT_ROOT / "data" / "raw" / "dataset.csv"
DEFAULT_PROCESSED_PATH = _PROJECT_ROOT / "data" / "processed" / "clean_data.csv"

DEFAULT_DROP_COLUMNS = (
    # Identifiers / URLs / free-text columns (dropped only if present)
    "id",
    "url",
    "member_id",
    "desc",
    "title",
    "loanid",
    "loan_id",
)

_RE_NON_ALNUM = re.compile(r"[^0-9a-zA-Z]+")


def load_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw loan dataset from CSV."""
    csv_path = Path(path) if path is not None else DEFAULT_RAW_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def _to_snake(name: str) -> str:
    s = str(name).strip()
    s = _RE_NON_ALNUM.sub("_", s)
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s.lower()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to snake_case and apply common renames."""
    out = df.copy()
    out.columns = [_to_snake(c) for c in out.columns]

    # Map common dataset variants -> canonical names used across src/.
    rename_map = {
        # Target
        "default": "default",
        "is_default": "default",
        # Numeric basics
        "income": "annual_inc",
        "annual_income": "annual_inc",
        "annual_inc": "annual_inc",
        "loanamount": "loan_amnt",
        "loan_amount": "loan_amnt",
        "loan_amnt": "loan_amnt",
        "interestrate": "int_rate",
        "interest_rate": "int_rate",
        "int_rate": "int_rate",
        "loanterm": "term",
        "loan_term": "term",
        "term": "term",
        "creditscore": "credit_score",
        "credit_score": "credit_score",
        # Misc (kept as-is if present)
        "dti_ratio": "dti_ratio",
        "dtiratio": "dti_ratio",
    }

    # Apply renames only for keys that exist.
    present = {k: v for k, v in rename_map.items() if k in out.columns and k != v}
    if present:
        out = out.rename(columns=present)

    # Ensure we have fico_range_low/high if we only have one score.
    if "credit_score" in out.columns:
        if "fico_range_low" not in out.columns:
            out["fico_range_low"] = out["credit_score"]
        if "fico_range_high" not in out.columns:
            out["fico_range_high"] = out["credit_score"]

    return out


def clean_term_column(series: pd.Series) -> pd.Series:
    """Convert values like '36 months' to numeric months (e.g. 36)."""
    extracted = series.astype(str).str.extract(r"(\d+)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _parse_emp_length_value(value: object) -> float:
    if pd.isna(value) or value is None:
        return np.nan
    s = str(value).strip().lower()
    if s in ("", "nan", "n/a", "none"):
        return np.nan
    if "year" not in s:
        match = re.search(r"(\d+)", s)
        return float(match.group(1)) if match else np.nan
    if "<" in s:
        return 0.0
    if "10+" in s or s.startswith("10+"):
        return 10.0
    match = re.search(r"(\d+)", s)
    return float(match.group(1)) if match else np.nan


def clean_emp_length_column(series: pd.Series) -> pd.Series:
    """Convert values like '10+ years' or '2 years' to numeric years."""
    return series.map(_parse_emp_length_value).astype(float)


def drop_irrelevant_columns(
    df: pd.DataFrame,
    columns: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Drop identifier / free-text columns that are not useful for modeling."""
    to_drop = list(columns) if columns is not None else list(DEFAULT_DROP_COLUMNS)
    present = [c for c in to_drop if c in df.columns]
    return df.drop(columns=present) if present else df.copy()


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute numerical columns with median and categorical with mode."""
    out = df.copy()
    numeric_cols = out.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        med = out[col].median()
        if pd.isna(med):
            med = 0.0
        out[col] = out[col].fillna(med)

    cat_cols = out.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        mode = out[col].mode(dropna=True)
        fill_value = mode.iloc[0] if len(mode) else "__missing__"
        out[col] = out[col].fillna(fill_value)
    return out


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode all object/category/bool columns (keeps output numeric)."""
    out = df.copy()
    cat_cols = out.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    if not cat_cols:
        return out
    out = pd.get_dummies(out, columns=cat_cols, drop_first=False, dtype=np.int8)
    return out


def clean_data(
    df: pd.DataFrame,
    *,
    drop_columns: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """
    Full cleaning pipeline: normalize columns, drop columns, parse term/emp_length,
    impute, and one-hot encode categoricals.

    Returns a cleaned dataframe.
    """
    out = normalize_columns(df)
    out = drop_irrelevant_columns(out, columns=drop_columns)

    if "term" in out.columns:
        out["term"] = clean_term_column(out["term"])
    if "emp_length" in out.columns:
        out["emp_length"] = clean_emp_length_column(out["emp_length"])

    out = fill_missing_values(out)
    out = one_hot_encode(out)

    # Final guard: ensure model-ready (numeric only).
    non_numeric = out.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        out = out.drop(columns=non_numeric)
    return out


def save_data(df: pd.DataFrame, path: Path | str | None = None) -> None:
    """Write processed data to CSV under data/processed/."""
    out_path = Path(path) if path is not None else DEFAULT_PROCESSED_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def run_pipeline(
    raw_path: Path | str | None = None,
    processed_path: Path | str | None = None,
    *,
    drop_columns: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Load, clean, save, and return the cleaned dataframe."""
    df = load_data(raw_path)
    df = clean_data(
        df,
        drop_columns=drop_columns,
    )
    save_data(df, processed_path)
    return df


if __name__ == "__main__":
    run_pipeline()
