"""Evaluation helpers. Accuracy is deliberately absent: at 0.17% prevalence it mostly measures 'not fraud'."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(y, prob, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, prob)),
        "pr_auc_no_skill_baseline": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, prob)),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def best_f1_threshold(y, prob) -> float:
    """Threshold that maximises F1 on the data given (use validation data only)."""
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    if len(thresholds) == 0:
        return 0.5
    best = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best])


def bootstrap_ci(y, prob, threshold: float, n_boot: int = 1000, seed: int = 42) -> dict:
    """95% bootstrap confidence intervals. Resamples frauds and non-frauds separately so every
    resample contains frauds (the test set holds only about 98 of them)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    stats = {"pr_auc": [], "precision": [], "recall": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yb, pb = y[idx], prob[idx]
        pred = pb >= threshold
        stats["pr_auc"].append(average_precision_score(yb, pb))
        stats["precision"].append(precision_score(yb, pred, zero_division=0))
        stats["recall"].append(recall_score(yb, pred, zero_division=0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}
