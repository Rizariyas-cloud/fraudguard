"""Phase 3: cost-sensitive threshold, chosen on VALIDATION data only.

Cost model (all assumptions live in src/constants.py):
  missed fraud  -> lose the transaction Amount x FRAUD_LOSS_MULTIPLIER
  every alert   -> COST_PER_REVIEW of analyst time
  constraint    -> alerts per day must not exceed DAILY_REVIEW_CAPACITY
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import COST_PER_REVIEW, DAILY_REVIEW_CAPACITY, FRAUD_LOSS_MULTIPLIER

THRESHOLD_GRID = np.unique(np.round(np.concatenate([
    np.linspace(0.001, 0.05, 50), np.linspace(0.05, 0.99, 95)]), 4))


def cost_row(y, prob, amount, threshold, days, cost_per_review=COST_PER_REVIEW,
             loss_multiplier=FRAUD_LOSS_MULTIPLIER, capacity=DAILY_REVIEW_CAPACITY) -> dict:
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    amount = np.asarray(amount, dtype=float)
    flag = prob >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    fraud_loss = float(amount[~flag & (y == 1)].sum() * loss_multiplier)
    review_cost = float(flag.sum() * cost_per_review)
    alerts_per_day = flag.sum() / days
    return {
        "threshold": float(threshold), "alerts": int(flag.sum()), "alerts_per_day": float(alerts_per_day),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "fraud_loss_per_day": fraud_loss / days, "review_cost_per_day": review_cost / days,
        "total_cost_per_day": (fraud_loss + review_cost) / days,
        "within_capacity": bool(alerts_per_day <= capacity),
    }


def sweep(y, prob, amount, days, grid=THRESHOLD_GRID, **kw) -> pd.DataFrame:
    return pd.DataFrame([cost_row(y, prob, amount, t, days, **kw) for t in grid])


def choose(sweep_df: pd.DataFrame) -> pd.Series:
    """Lowest expected cost among thresholds that fit analyst capacity."""
    feasible = sweep_df[sweep_df["within_capacity"]]
    if feasible.empty:
        raise ValueError("No threshold keeps alerts within DAILY_REVIEW_CAPACITY; raise capacity.")
    return feasible.loc[feasible["total_cost_per_day"].idxmin()]


def no_model_cost_per_day(y, amount, days, loss_multiplier=FRAUD_LOSS_MULTIPLIER) -> float:
    """Baseline with no model: nothing is reviewed, every fraud is lost."""
    y = np.asarray(y).astype(int)
    return float(np.asarray(amount)[y == 1].sum() * loss_multiplier / days)


def sensitivity(y, prob, amount, days) -> pd.DataFrame:
    """How the chosen threshold moves when the assumptions change (break-even analysis)."""
    rows = []
    for review_mult in (0.5, 1, 2, 4):
        for cap in (DAILY_REVIEW_CAPACITY // 2, DAILY_REVIEW_CAPACITY, DAILY_REVIEW_CAPACITY * 2):
            s = sweep(y, prob, amount, days, cost_per_review=COST_PER_REVIEW * review_mult, capacity=cap)
            try:
                best = choose(s)
                rows.append({"cost_per_review": COST_PER_REVIEW * review_mult, "capacity_per_day": cap,
                             "chosen_threshold": best["threshold"], "recall": best["recall"],
                             "alerts_per_day": best["alerts_per_day"],
                             "total_cost_per_day": best["total_cost_per_day"]})
            except ValueError:
                rows.append({"cost_per_review": COST_PER_REVIEW * review_mult, "capacity_per_day": cap,
                             "chosen_threshold": None, "recall": None, "alerts_per_day": None,
                             "total_cost_per_day": None})
    return pd.DataFrame(rows)
