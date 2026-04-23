"""Run inference with the trained model and scaler."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_preprocessing import clean_data, normalize_columns
from feature_engineering import create_features
from train_model import FEATURES_PATH, MODEL_PATH, SCALER_PATH, TARGET_CANDIDATES


def _ensure_non_empty_file(path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"File is empty (placeholder). Re-run training: {path}")


def _load_feature_schema() -> np.ndarray:
    """
    Load the full training feature schema.

    We intentionally do NOT rely on `scaler.feature_names_in_` because the scaler is
    fit only on continuous columns in training. The classifier expects the full
    feature matrix order saved in `models/feature_columns.json`.
    """
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Missing file: {FEATURES_PATH}")
    return np.asarray(json.loads(FEATURES_PATH.read_text()))


def _to_dataframe(input_data: dict[str, Any] | pd.DataFrame) -> pd.DataFrame:
    if isinstance(input_data, pd.DataFrame):
        return input_data.copy()
    if not isinstance(input_data, dict):
        raise TypeError("input_data must be a dict or pd.DataFrame")
    return pd.DataFrame([input_data])


def _drop_target_columns(df: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in TARGET_CANDIDATES if c in df.columns]
    return df.drop(columns=present) if present else df


def _build_features_preprocessed(df: pd.DataFrame, feature_names: np.ndarray) -> pd.DataFrame:
    """Use rows that already contain the training feature columns (numeric matrix)."""
    cols = list(feature_names)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            "Input is missing required feature columns after preprocessing: "
            f"{missing[:10]}{'...' if len(missing) > 10 else ''}"
        )
    X = df.loc[:, cols].apply(pd.to_numeric, errors="coerce")
    return X


def _build_features_from_raw(df: pd.DataFrame, feature_names: np.ndarray) -> pd.DataFrame:
    """Run the same cleaning and feature engineering as training, then align columns."""
    # Normalize columns first so UI inputs like Income/LoanAmount work.
    normalized = normalize_columns(df)
    cleaned = clean_data(normalized)
    engineered = create_features(cleaned)
    engineered = _drop_target_columns(engineered)
    X_num = engineered.select_dtypes(include=[np.number])
    return X_num.reindex(columns=list(feature_names), fill_value=0.0)


def _features_for_model(df: pd.DataFrame, feature_names: np.ndarray) -> pd.DataFrame:
    if set(feature_names).issubset(df.columns):
        return _build_features_preprocessed(df, feature_names)
    return _build_features_from_raw(df, feature_names)


def _apply_scaling_like_training(X: pd.DataFrame, scaler: Any) -> np.ndarray:
    """
    Apply the scaler the same way as in training.

    In training, `StandardScaler` is fit on the continuous columns only; one-hot/binary
    columns remain unscaled. We detect the scaler's fitted columns by `n_features_in_`
    and `feature_names_in_` when available.
    """
    cols = X.columns.tolist()

    n_in = getattr(scaler, "n_features_in_", None)
    names_in = getattr(scaler, "feature_names_in_", None)
    if names_in is not None:
        cont_cols = [c for c in list(names_in) if c in cols]
    elif n_in is not None and int(n_in) <= len(cols):
        # Best-effort fallback: assume scaler was fit on the first n continuous columns.
        cont_cols = cols[: int(n_in)]
    else:
        cont_cols = []

    X_out = X.astype(float).copy()
    if cont_cols:
        X_out[cont_cols] = scaler.transform(X_out[cont_cols])
    return X_out.to_numpy()


def predict(input_data: dict[str, Any] | pd.DataFrame) -> int:
    """
    Run default/no-default prediction (0 or 1).

    Loads ``models/model.pkl`` and ``models/scaler.pkl``. Accepts one observation as a
    dict. The dict can use either raw-dataset keys (e.g. ``Income``, ``LoanAmount``)
    or canonical keys (e.g. ``annual_inc``, ``loan_amnt``). The input is normalized,
    cleaned, feature-engineered, aligned to the training feature schema, scaled, and
    predicted.

    Parameters
    ----------
    input_data :
        Mapping of column -> value for one loan, or a DataFrame of loans.

    Returns
    -------
    int
        ``0`` or ``1``.
    """
    _ensure_non_empty_file(MODEL_PATH)
    _ensure_non_empty_file(SCALER_PATH)
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_names = _load_feature_schema()

    df = _to_dataframe(input_data)
    df = _drop_target_columns(df)

    X = _features_for_model(df, feature_names)
    X_scaled = _apply_scaling_like_training(X, scaler)
    y_hat = model.predict(X_scaled).astype(int)
    return int(np.asarray(y_hat).ravel()[0])
