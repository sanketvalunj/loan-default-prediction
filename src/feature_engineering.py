"""Feature construction and selection for loan default prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division; 0 where denominator is 0/NaN (keeps output numeric)."""
    num = pd.to_numeric(numerator, errors="coerce").astype(float)
    den = pd.to_numeric(denominator, errors="coerce").astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = num / den
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    ratio = ratio.where(den != 0, np.nan)
    return ratio.fillna(0.0)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features to a cleaned loan dataframe.

    Features:
        - loan_income_ratio = loan_amnt / annual_inc
        - fico_avg = (fico_range_low + fico_range_high) / 2
        - emi = loan_amnt / term
        - emi_income_ratio = emi / annual_inc
    """
    out = df.copy()

    if {"loan_amnt", "annual_inc"}.issubset(out.columns):
        out["loan_income_ratio"] = _safe_divide(out["loan_amnt"], out["annual_inc"])

    if {"fico_range_low", "fico_range_high"}.issubset(out.columns):
        low = pd.to_numeric(out["fico_range_low"], errors="coerce")
        high = pd.to_numeric(out["fico_range_high"], errors="coerce")
        out["fico_avg"] = ((low + high) / 2.0).fillna(0.0)

    if {"loan_amnt", "term"}.issubset(out.columns):
        out["emi"] = _safe_divide(out["loan_amnt"], out["term"])

    if "emi" in out.columns and "annual_inc" in out.columns:
        out["emi_income_ratio"] = _safe_divide(out["emi"], out["annual_inc"])

    # Guard: ensure output stays numeric-only for modeling.
    non_numeric = out.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        out = out.drop(columns=non_numeric)
    return out
