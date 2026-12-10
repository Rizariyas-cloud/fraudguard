"""Phase 7: SIMULATED drift across a static two-day dataset. No live traffic is monitored.

The test set is sorted by Time and cut into sequential windows. Each window is compared with a
REFERENCE taken from the training split, which spans both days and all hours. Comparing windows with
each other (for example night vs day) would flag normal daily patterns as drift.

Two checks:
  - data drift:   PSI per feature vs the training reference (Time excluded: it differs by design)
                  and a KS test on the score distribution vs validation scores
  - performance:  window PR-AUC vs validation PR-AUC, only when the window holds enough frauds
                  for PR-AUC to mean anything (MIN_WINDOW_FRAUDS)

Limitation: with only two days of data, a daily cycle and genuine drift cannot be fully separated.
A real system would compare each window with the same hours on earlier days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

from src.constants import DRIFT_WINDOWS, FEATURES, MIN_WINDOW_FRAUDS, PRAUC_DROP_TOLERANCE, PSI_THRESHOLD


def psi(reference, current, bins: int = 10) -> float:
    """Population stability index with quantile bins taken from the reference."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = np.clip(ref_share, 1e-6, None), np.clip(cur_share, 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def drift_report(X_reference_raw: pd.DataFrame, reference_prob, reference_pr_auc: float,
                 X_test_raw: pd.DataFrame, y_test, prob, n_windows: int = DRIFT_WINDOWS) -> pd.DataFrame:
    """X_reference_raw: training features (unscaled). reference_prob / reference_pr_auc: from validation."""
    frame = X_test_raw[FEATURES].copy()
    frame["y"] = np.asarray(y_test).astype(int)
    frame["prob"] = np.asarray(prob, float)
    frame = frame.sort_values("Time").reset_index(drop=True)
    windows = np.array_split(np.arange(len(frame)), n_windows)
    psi_features = [f for f in FEATURES if f != "Time"]
    reference_prob = np.asarray(reference_prob, float)

    rows = []
    for w, idx in enumerate(windows):
        cur = frame.iloc[idx]
        feature_psi = {f: psi(X_reference_raw[f], cur[f]) for f in psi_features}
        worst = max(feature_psi, key=feature_psi.get)
        ks = ks_2samp(reference_prob, cur["prob"])
        n_fraud = int(cur["y"].sum())
        enough_labels = n_fraud >= MIN_WINDOW_FRAUDS
        prauc = average_precision_score(cur["y"], cur["prob"]) if n_fraud > 0 else np.nan
        prauc_drop = reference_pr_auc - prauc if n_fraud > 0 else np.nan
        drift_flag = feature_psi[worst] > PSI_THRESHOLD
        perf_flag = bool(enough_labels and prauc_drop > PRAUC_DROP_TOLERANCE)
        rows.append({
            "window": w, "time_start_s": float(cur["Time"].min()), "time_end_s": float(cur["Time"].max()),
            "hours_covered": float((cur["Time"].max() - cur["Time"].min()) / 3600),
            "n": len(cur), "n_fraud": n_fraud, "max_psi": feature_psi[worst], "max_psi_feature": worst,
            "score_ks_stat": float(ks.statistic), "score_ks_pvalue": float(ks.pvalue),
            "pr_auc": prauc, "pr_auc_drop_vs_validation": prauc_drop,
            "enough_frauds_for_pr_auc": enough_labels,
            "drift_flag": bool(drift_flag), "performance_flag": perf_flag,
            "retrain_trigger": bool(drift_flag or perf_flag),
        })
    return pd.DataFrame(rows)
