"""Train and persist the loan default prediction model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from scipy.stats import randint, uniform
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedShuffleSplit,
    train_test_split,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from paths import get_project_root

_PROJECT_ROOT = get_project_root()
DEFAULT_DATA_PATH = _PROJECT_ROOT / "data" / "processed" / "clean_data.csv"
MODEL_PATH = _PROJECT_ROOT / "models" / "model.pkl"
SCALER_PATH = _PROJECT_ROOT / "models" / "scaler.pkl"
FEATURES_PATH = _PROJECT_ROOT / "models" / "feature_columns.json"

TARGET_CANDIDATES = ("default", "loan_status", "target", "label", "Default", "LoanStatus")


def load_processed_data(path: Path | str | None = None) -> pd.DataFrame:
    """Load processed features from clean_data.csv."""
    csv_path = Path(path) if path is not None else DEFAULT_DATA_PATH
    if not csv_path.is_file():
        raise FileNotFoundError(f"Processed data not found: {csv_path}")
    return pd.read_csv(csv_path)


def _resolve_target_column(df: pd.DataFrame, target_column: str | None) -> str:
    if target_column is not None:
        if target_column not in df.columns:
            raise KeyError(f"Target column not in data: {target_column!r}")
        return target_column
    lowered = {c.lower(): c for c in df.columns}
    for cand in TARGET_CANDIDATES:
        if cand in df.columns:
            return cand
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    raise ValueError(
        "Could not infer target column. Pass target_column=... "
        f"(tried {TARGET_CANDIDATES}). Available: {list(df.columns)}"
    )


def _prepare_target(y: pd.Series) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Build binary target with positive class 1 = loan default / adverse outcome.
    Returns (y_array, info) where info may contain a fitted LabelEncoder.
    """
    if y.dtype in (np.float64, np.float32, np.int64, np.int32, bool):
        vals = np.unique(y.dropna().to_numpy())
        if len(vals) <= 2 and set(vals.astype(int).tolist()).issubset({0, 1}):
            return y.astype(int).to_numpy(), {}

    s = y.astype(str).str.lower()
    positive = (
        s.str.contains("charg", case=False, na=False)
        | s.str.contains(r"\bdefault\b", case=False, na=False)
        | s.str.contains(r"late", case=False, na=False)
    )
    if positive.any() and (~positive.fillna(False)).any():
        return positive.astype(int).to_numpy(), {}

    le = LabelEncoder()
    encoded = le.fit_transform(y.astype(str))
    if len(le.classes_) != 2:
        raise ValueError(
            f"Expected binary target; got {len(le.classes_)} classes: {list(le.classes_)}. "
            "Pass a binary column or loan_status-style strings."
        )
    return encoded, {"label_encoder": le}


def split_features_target(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Split dataframe into X and binary y; drops target from features."""
    col = _resolve_target_column(df, target_column)
    y, _ = _prepare_target(df[col])
    X = df.drop(columns=[col])
    # If preprocessing left any categoricals behind, encode them now.
    non_num = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_num:
        X = pd.get_dummies(X, columns=non_num, drop_first=False, dtype=np.int8)
    X = X.select_dtypes(include=[np.number]).copy()
    if X.shape[1] == 0:
        raise ValueError("No numeric feature columns after dropping target.")
    return X, y, col


def train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Train baseline classifiers and return list of metric dicts with fitted estimators."""
    models: dict[str, Any] = {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
        ),
    }

    results: list[dict[str, Any]] = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        results.append(
            {
                "name": name,
                "model": clf,
                "accuracy": float(accuracy_score(y_test, pred)),
                "recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
            }
        )
    return results


def _json_friendly_params(params: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy scalars from RandomizedSearchCV to plain Python types."""
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (np.floating, float)):
            out[k] = float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def _stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Take a stratified subset for faster hyperparameter search on large datasets."""
    n = len(y)
    if n <= max_samples:
        return X, y
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=max_samples,
        random_state=random_state,
    )
    idx_train, _ = next(splitter.split(X, y))
    return X[idx_train], y[idx_train]


def train_hist_gbm_tuned(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    random_state: int = 42,
    n_iter: int = 25,
    cv: int = 3,
    tuning_sample_size: int = 50_000,
) -> dict[str, Any]:
    """
    Fallback: sklearn HistGradientBoosting + RandomizedSearchCV (accuracy).

    Used when XGBoost cannot load (e.g. missing OpenMP / libomp on macOS).
    """
    X_tune, y_tune = _stratified_subsample(
        X_train, y_train, tuning_sample_size, random_state
    )
    sw_tune = compute_sample_weight("balanced", y_tune)
    sw_full = compute_sample_weight("balanced", y_train)

    base = HistGradientBoostingClassifier(random_state=random_state)
    param_distributions = {
        "learning_rate": uniform(0.02, 0.28),
        "max_iter": randint(100, 450),
        "max_depth": randint(3, 16),
        "min_samples_leaf": randint(10, 120),
        "l2_regularization": uniform(0.0, 3.0),
        "max_leaf_nodes": randint(20, 64),
    }
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="accuracy",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_tune, y_tune, sample_weight=sw_tune)

    best_params = _json_friendly_params(dict(search.best_params_))
    final = HistGradientBoostingClassifier(
        random_state=random_state,
        **best_params,
    )
    final.fit(X_train, y_train, sample_weight=sw_full)
    pred = final.predict(X_test)

    return {
        "name": "hist_gbm_tuned",
        "model": final,
        "accuracy": float(accuracy_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
        "best_params": best_params,
        "cv_best_accuracy": float(search.best_score_),
        "boosting_backend": "sklearn_hist_gbm",
    }


def train_xgboost_tuned(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    random_state: int = 42,
    n_iter: int = 25,
    cv: int = 3,
    tuning_sample_size: int = 50_000,
) -> dict[str, Any]:
    """
    Train XGBoost with RandomizedSearchCV optimizing accuracy.

    Uses a stratified subsample of the training set for search (when large), then
    refits the best estimator on the full training set so the saved model uses all data.

    On macOS, XGBoost needs OpenMP (``brew install libomp``). If import/load fails,
    falls back to :func:`train_hist_gbm_tuned`.
    """
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # noqa: BLE001 — import / dylib errors vary by platform
        out = train_hist_gbm_tuned(
            X_train,
            y_train,
            X_test,
            y_test,
            random_state=random_state,
            n_iter=n_iter,
            cv=cv,
            tuning_sample_size=tuning_sample_size,
        )
        out["xgboost_unavailable"] = str(exc)
        return out

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    # Weight positive class for imbalance (defaults to 1.0 if no positives).
    scale_pos_weight = (n_neg / max(n_pos, 1)) if n_pos > 0 else 1.0

    X_tune, y_tune = _stratified_subsample(
        X_train, y_train, tuning_sample_size, random_state
    )

    base = XGBClassifier(
        random_state=random_state,
        n_jobs=-1,
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
    )

    param_distributions = {
        "max_depth": randint(3, 12),
        "learning_rate": uniform(0.01, 0.29),
        "n_estimators": randint(80, 400),
        "subsample": uniform(0.6, 0.39),
        "colsample_bytree": uniform(0.6, 0.39),
        "min_child_weight": randint(1, 10),
        "reg_lambda": uniform(0.5, 9.5),
        "gamma": uniform(0.0, 4.0),
    }

    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="accuracy",
        cv=cv,
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    search.fit(X_tune, y_tune)

    best_params = _json_friendly_params(dict(search.best_params_))
    final = XGBClassifier(
        **best_params,
        random_state=random_state,
        n_jobs=-1,
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
    )
    final.fit(X_train, y_train)
    pred = final.predict(X_test)

    return {
        "name": "xgboost_tuned",
        "model": final,
        "accuracy": float(accuracy_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred, pos_label=1, zero_division=0)),
        "best_params": best_params,
        "cv_best_accuracy": float(search.best_score_),
        "boosting_backend": "xgboost",
    }


def select_best_model(
    results: list[dict[str, Any]],
    *,
    primary: str = "accuracy",
) -> dict[str, Any]:
    """Pick best model by accuracy (default) or recall; break ties with the other metric."""
    if primary == "recall":
        return max(results, key=lambda r: (r["recall"], r["accuracy"]))
    return max(results, key=lambda r: (r["accuracy"], r["recall"]))


def run_training(
    data_path: Path | str | None = None,
    target_column: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """
    Load data, scale numeric features, train baselines + tuned XGBoost, save best (by accuracy).

    Returns
    -------
    summary
        Metrics per model, paths, feature list, and chosen estimator name.
    X_test_scaled
        Held-out test features (same split used for metrics in ``summary``).
    y_test
        Held-out test labels.
    """
    df = load_processed_data(data_path)
    X, y, used_target = split_features_target(df, target_column=target_column)

    _, counts = np.unique(y, return_counts=True)
    stratify = y if len(counts) == 2 and int(np.min(counts)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    scaler = StandardScaler()
    # Scale only continuous-ish numeric columns; keep one-hot/binary columns unscaled.
    binary_cols = [c for c in X_train.columns if set(pd.unique(X_train[c].dropna())).issubset({0, 1})]
    cont_cols = [c for c in X_train.columns if c not in set(binary_cols)]

    # StandardScaler outputs float values. If we try to assign those floats back into
    # int64 columns, pandas will raise a dtype error. We therefore cast the continuous
    # columns to float first and write scaled values into *separate* DataFrames.
    if cont_cols:
        X_train[cont_cols] = X_train[cont_cols].astype(float)
        X_test[cont_cols] = X_test[cont_cols].astype(float)

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    if cont_cols:
        X_train_scaled[cont_cols] = scaler.fit_transform(X_train[cont_cols])
        X_test_scaled[cont_cols] = scaler.transform(X_test[cont_cols])
    else:
        scaler.fit(np.zeros((len(X_train), 1), dtype=float))

    results = train_models(
        X_train_scaled.to_numpy(),
        y_train,
        X_test_scaled.to_numpy(),
        y_test,
        random_state=random_state,
    )
    xgb_result = train_xgboost_tuned(
        X_train_scaled.to_numpy(),
        y_train,
        X_test_scaled.to_numpy(),
        y_test,
        random_state=random_state,
    )
    boost_backend = xgb_result.pop("boosting_backend", None)
    xgb_unavail = xgb_result.pop("xgboost_unavailable", None)
    xgb_params = xgb_result.pop("best_params", {})
    xgb_cv = xgb_result.pop("cv_best_accuracy", None)
    results.append(xgb_result)

    best = select_best_model(results, primary="accuracy")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    FEATURES_PATH.write_text(json.dumps(list(X.columns), indent=2))

    summary = {
        "target_column": used_target,
        "feature_columns": list(X.columns),
        "models": [
            {
                "name": r["name"],
                "accuracy": r["accuracy"],
                "recall": r["recall"],
            }
            for r in results
        ],
        "best_model": best["name"],
        "boosting_backend": boost_backend,
        **({"xgboost_unavailable_reason": xgb_unavail} if xgb_unavail else {}),
        "tuned_boosting_best_params": xgb_params,
        "tuned_boosting_cv_best_accuracy": xgb_cv,
        "model_path": str(MODEL_PATH),
        "scaler_path": str(SCALER_PATH),
        "feature_columns_path": str(FEATURES_PATH),
    }
    return summary, X_test_scaled.to_numpy(), y_test


if __name__ == "__main__":
    out, _, _ = run_training()
    print("Target:", out["target_column"])
    for m in out["models"]:
        print(f"  {m['name']}: accuracy={m['accuracy']:.4f} recall={m['recall']:.4f}")
    print("Best (accuracy, then recall):", out["best_model"])
    print("Boosting backend:", out.get("boosting_backend"))
    if out.get("xgboost_unavailable_reason"):
        print("XGBoost note:", out["xgboost_unavailable_reason"])
    if out.get("tuned_boosting_best_params"):
        print("Tuned boosting best params:", out["tuned_boosting_best_params"])
        print("Tuned boosting CV best accuracy:", out.get("tuned_boosting_cv_best_accuracy"))
    print("Saved:", out["model_path"], out["scaler_path"])
