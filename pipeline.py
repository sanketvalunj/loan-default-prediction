"""End-to-end pipeline: load raw data, preprocess, feature engineering, train, evaluate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import joblib  # noqa: E402

from data_preprocessing import clean_data, load_data, save_data  # noqa: E402
from evaluate_model import evaluate_model  # noqa: E402
from feature_engineering import create_features  # noqa: E402
from train_model import MODEL_PATH, run_training  # noqa: E402


def run_full_pipeline(
    raw_path: Path | str | None = None,
    processed_path: Path | str | None = None,
    target_column: str | None = None,
    *,
    show_plot: bool = True,
) -> dict[str, Any]:
    """
    Run load → preprocess → feature engineering → save processed CSV → train → evaluate.

    Uses ``data_preprocessing``, ``feature_engineering``, ``train_model``, and
    ``evaluate_model`` from ``src/``.
    """
    df = load_data(raw_path)
    cleaned = clean_data(df)
    featured = create_features(cleaned)
    save_data(featured, processed_path)

    summary, X_test_s, y_test = run_training(
        data_path=processed_path,
        target_column=target_column,
    )

    model = joblib.load(MODEL_PATH)
    evaluate_model(model, X_test_s, y_test, show_plot=show_plot)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run full loan default prediction pipeline (raw → processed → train → evaluate).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Do not open the confusion matrix window (still prints metrics).",
    )
    args = parser.parse_args()

    summary = run_full_pipeline(show_plot=not args.no_plot)

    print("\n=== Pipeline complete ===")
    print("Target column:", summary["target_column"])
    print("Best model:", summary["best_model"])
    for m in summary["models"]:
        print(f"  {m['name']}: accuracy={m['accuracy']:.4f} recall={m['recall']:.4f}")
    print("Saved:", summary["model_path"], summary["scaler_path"])


if __name__ == "__main__":
    main()
