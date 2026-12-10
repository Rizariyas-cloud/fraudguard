"""End-to-end checks on the trained (synthetic, quick) pipeline: numbers come from the run, the
threshold comes from validation, and the reported test metrics can be recomputed from saved predictions."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src import constants as C
from src.threshold import choose, cost_row, no_model_cost_per_day, sweep


def test_metrics_file_written(trained):
    saved = json.loads((C.RESULTS / "metrics.json").read_text())
    assert saved["test"]["pr_auc"] == pytest.approx(trained["test"]["pr_auc"])
    assert saved["threshold"]["chosen_on"] == "validation"
    assert "accuracy" not in json.dumps(saved).lower()


def test_reported_numbers_match_saved_predictions(trained):
    preds = pd.read_csv(C.RESULTS / "test_predictions.csv.gz")
    assert average_precision_score(preds["y"], preds["prob"]) == pytest.approx(trained["test"]["pr_auc"])
    assert trained["test"]["pr_auc_no_skill_baseline"] == pytest.approx(preds["y"].mean())


def test_threshold_reproducible_from_validation_only(trained):
    val = pd.read_csv(C.RESULTS / "val_predictions.csv.gz")
    days = trained["dataset"]["days_covered"] * len(val) / trained["dataset"]["n_rows"]
    best = choose(sweep(val["y"], val["prob"], val["Amount"], days))
    assert best["threshold"] == pytest.approx(trained["threshold"]["value"])


def test_chosen_threshold_respects_capacity(trained):
    assert trained["threshold"]["val_alerts_per_day"] <= C.DAILY_REVIEW_CAPACITY


def test_cost_model():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.2, 0.8, 0.1])
    amount = np.array([100.0, 50.0, 10.0, 10.0])
    row = cost_row(y, prob, amount, threshold=0.5, days=1, cost_per_review=2.0, capacity=10)
    assert row["fraud_loss_per_day"] == 50.0          # the missed fraud
    assert row["review_cost_per_day"] == 4.0          # two alerts x 2.0
    assert row["recall"] == 0.5 and row["precision"] == 0.5
    assert no_model_cost_per_day(y, amount, days=1) == 150.0


def test_demo_batch_has_no_labels(trained):
    demo = pd.read_csv(C.DEMO_DIR / "demo_batch.csv")
    assert "Class" not in demo.columns


def test_drift_ignores_pr_auc_when_window_has_few_frauds():
    from src.drift import drift_report
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(rng.normal(size=(n, len(C.FEATURES))), columns=C.FEATURES)
    X["Time"] = np.arange(n, dtype=float)
    X["Amount"] = rng.uniform(1, 100, n)
    y = np.zeros(n, dtype=int)
    y[[10, 300]] = 1                                   # far fewer than MIN_WINDOW_FRAUDS per window
    prob = rng.uniform(0, 1, n)                        # a useless model: PR-AUC near the fraud rate
    report = drift_report(X, prob, 0.95, X, y, prob, n_windows=3)
    assert not report["performance_flag"].any()
    assert not report["enough_frauds_for_pr_auc"].any()
    assert report["max_psi"].max() < C.PSI_THRESHOLD   # same distribution as the reference
