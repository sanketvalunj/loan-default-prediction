"""Evaluate trained model metrics and diagnostics."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    *,
    show_plot: bool = True,
) -> dict[str, float]:
    """
    Evaluate a classifier on held-out data.

    Computes accuracy, precision, recall, and F1; prints sklearn's classification
    report; plots a confusion matrix (seaborn heatmap on matplotlib).

    For binary problems, positive class is 1 (default). For more than two
    classes, precision/recall/F1 use macro averaging.

    Parameters
    ----------
    model :
        Estimator with ``predict``.
    X_test :
        Feature matrix (same shape/preprocessing as training, e.g. scaled).
    y_test :
        True labels.
    show_plot :
        If True, call ``plt.show()`` after drawing the matrix.

    Returns
    -------
    dict
        ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    y_pred = model.predict(X_test)
    y_true = np.asarray(y_test).ravel()
    y_hat = np.asarray(y_pred).ravel()

    label_order = np.sort(np.unique(np.concatenate([y_true, y_hat])))
    n_classes = len(label_order)
    average = "binary" if n_classes == 2 else "macro"
    pos_kw: dict[str, Any] = {}
    if n_classes == 2:
        pos_kw["pos_label"] = 1

    accuracy = float(accuracy_score(y_true, y_hat))
    precision = float(
        precision_score(y_true, y_hat, average=average, zero_division=0, **pos_kw)
    )
    recall = float(recall_score(y_true, y_hat, average=average, zero_division=0, **pos_kw))
    f1 = float(f1_score(y_true, y_hat, average=average, zero_division=0, **pos_kw))

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print()
    print(classification_report(y_true, y_hat, zero_division=0))

    cm = confusion_matrix(y_true, y_hat, labels=label_order)
    tick_labels = [str(x) for x in label_order]
    if (
        len(label_order) == 2
        and np.allclose(label_order.astype(float), [0.0, 1.0])
    ):
        tick_labels = ["0 (no default)", "1 (default)"]

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


if __name__ == "__main__":
    import joblib

    from train_model import MODEL_PATH, run_training

    # Ensure evaluation uses the *same* test split used for model selection.
    summary, X_test_s, y_test = run_training()
    model = joblib.load(MODEL_PATH)
    print("Best model:", summary["best_model"])
    evaluate_model(model, X_test_s, y_test)
