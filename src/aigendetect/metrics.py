from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true, prob_positive, *, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    prob_positive = np.asarray(prob_positive, dtype=float)
    y_pred = (prob_positive >= threshold).astype(int)
    labels = [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()

    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "accuracy": _safe_metric(accuracy_score, y_true, y_pred),
        "precision": _safe_metric(precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe_metric(recall_score, y_true, y_pred, zero_division=0),
        "f1": _safe_metric(f1_score, y_true, y_pred, zero_division=0),
        "balanced_accuracy": _safe_metric(balanced_accuracy_score, y_true, y_pred),
        "matthews_corrcoef": _safe_metric(matthews_corrcoef, y_true, y_pred),
        "roc_auc": _safe_metric(roc_auc_score, y_true, prob_positive),
        "average_precision": _safe_metric(average_precision_score, y_true, prob_positive),
        "brier": _safe_metric(brier_score_loss, y_true, prob_positive),
        "ece_10": expected_calibration_error(y_true, prob_positive, n_bins=10),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def expected_calibration_error(y_true, prob_positive, *, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    prob_positive = np.asarray(prob_positive, dtype=float)
    confidence = np.maximum(prob_positive, 1.0 - prob_positive)
    predictions = (prob_positive >= 0.5).astype(int)
    correctness = (predictions == y_true).astype(float)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        lower, upper = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        if not mask.any():
            continue
        bin_weight = mask.mean()
        bin_accuracy = correctness[mask].mean()
        bin_confidence = confidence[mask].mean()
        ece += bin_weight * abs(bin_accuracy - bin_confidence)
    return float(ece)


def abstention_curve(
    y_true,
    prob_positive,
    *,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = [
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
            0.85,
            0.90,
            0.95,
            0.97,
            0.99,
        ]

    y_true = np.asarray(y_true, dtype=int)
    prob_positive = np.asarray(prob_positive, dtype=float)
    confidence = np.maximum(prob_positive, 1.0 - prob_positive)
    rows = []
    for cutoff in thresholds:
        keep = confidence >= cutoff
        coverage = float(keep.mean())
        row = {
            "confidence_cutoff": float(cutoff),
            "coverage": coverage,
            "abstention_rate": float(1.0 - coverage),
            "covered_n": int(keep.sum()),
        }
        if keep.any() and len(np.unique(y_true[keep])) > 1:
            row.update(binary_metrics(y_true[keep], prob_positive[keep]))
        elif keep.any():
            y_pred = (prob_positive[keep] >= 0.5).astype(int)
            row.update(
                {
                    "threshold": 0.5,
                    "n": int(keep.sum()),
                    "accuracy": _safe_metric(accuracy_score, y_true[keep], y_pred),
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                    "balanced_accuracy": _safe_metric(
                        balanced_accuracy_score, y_true[keep], y_pred
                    ),
                    "matthews_corrcoef": _safe_metric(matthews_corrcoef, y_true[keep], y_pred),
                    "roc_auc": np.nan,
                    "average_precision": np.nan,
                    "brier": _safe_metric(brier_score_loss, y_true[keep], prob_positive[keep]),
                    "ece_10": expected_calibration_error(y_true[keep], prob_positive[keep]),
                    "false_positive_rate": np.nan,
                    "false_negative_rate": np.nan,
                    "tp": np.nan,
                    "fp": np.nan,
                    "tn": np.nan,
                    "fn": np.nan,
                }
            )
        else:
            row.update(
                {
                    "threshold": 0.5,
                    "n": 0,
                    "accuracy": np.nan,
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                    "balanced_accuracy": np.nan,
                    "matthews_corrcoef": np.nan,
                    "roc_auc": np.nan,
                    "average_precision": np.nan,
                    "brier": np.nan,
                    "ece_10": np.nan,
                    "false_positive_rate": np.nan,
                    "false_negative_rate": np.nan,
                    "tp": np.nan,
                    "fp": np.nan,
                    "tn": np.nan,
                    "fn": np.nan,
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _safe_metric(fn, *args, **kwargs) -> float:
    try:
        return float(fn(*args, **kwargs))
    except ValueError:
        return float("nan")
