"""Phase 2: model comparison on the validation set (never on test)."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data import resample_train
from src.metrics import best_f1_threshold, evaluate


def candidate_models(seed: int, scale_pos_weight: float, quick: bool = False) -> dict:
    """name -> (estimator, uses_smote)."""
    n_trees = 60 if quick else 200
    n_boost = 80 if quick else 400
    xgb_params = dict(
        n_estimators=n_boost, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=seed,
    )
    return {
        "Dummy (no-skill)": (DummyClassifier(strategy="prior"), False),
        "Logistic Regression (balanced)": (
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed), False),
        "Random Forest (balanced)": (
            RandomForestClassifier(n_estimators=n_trees, max_depth=12, min_samples_leaf=5,
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=seed), False),
        "XGBoost (class-weighted)": (XGBClassifier(scale_pos_weight=scale_pos_weight, **xgb_params), False),
        "XGBoost + SMOTE": (XGBClassifier(**xgb_params), True),
    }


def compare(Xtr: pd.DataFrame, ytr: pd.Series, Xval: pd.DataFrame, yval: pd.Series,
            seeds=(42,), quick: bool = False):
    """Train every candidate for every seed, score on validation. Returns (per-run frame, fitted models
    for the first seed)."""
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    rows, fitted_first_seed = [], {}
    smote_cache = {}
    for seed in seeds:
        for name, (model, uses_smote) in candidate_models(seed, spw, quick).items():
            if uses_smote:
                if seed not in smote_cache:
                    smote_cache[seed] = resample_train(Xtr, ytr, seed)   # training split only
                X_fit, y_fit = smote_cache[seed]
            else:
                X_fit, y_fit = Xtr, ytr
            start = time.perf_counter()
            model.fit(X_fit, y_fit)
            fit_seconds = time.perf_counter() - start
            prob = model.predict_proba(Xval)[:, 1]
            at_05 = evaluate(yval, prob, 0.5)
            tuned_t = best_f1_threshold(yval, prob)
            tuned = evaluate(yval, prob, tuned_t)
            rows.append({
                "model": name, "seed": seed, "uses_smote": uses_smote,
                "val_pr_auc": at_05["pr_auc"], "pr_auc_baseline": at_05["pr_auc_no_skill_baseline"],
                "val_roc_auc": at_05["roc_auc"],
                "precision@0.5": at_05["precision"], "recall@0.5": at_05["recall"], "f1@0.5": at_05["f1"],
                "tuned_threshold": tuned_t, "precision@tuned": tuned["precision"],
                "recall@tuned": tuned["recall"], "f1@tuned": tuned["f1"],
                "tp@tuned": tuned["tp"], "fp@tuned": tuned["fp"], "fn@tuned": tuned["fn"], "tn@tuned": tuned["tn"],
                "fit_seconds": fit_seconds,
            })
            if seed == seeds[0]:
                fitted_first_seed[name] = model
    return pd.DataFrame(rows), fitted_first_seed


def summarise(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Mean and std across seeds, plus the selection decision and whether it is within noise."""
    agg = runs.groupby("model").agg(
        val_pr_auc_mean=("val_pr_auc", "mean"), val_pr_auc_std=("val_pr_auc", "std"),
        val_roc_auc_mean=("val_roc_auc", "mean"),
        precision_at_05=("precision@0.5", "mean"), recall_at_05=("recall@0.5", "mean"),
        f1_at_05=("f1@0.5", "mean"),
        precision_at_tuned=("precision@tuned", "mean"), recall_at_tuned=("recall@tuned", "mean"),
        f1_at_tuned=("f1@tuned", "mean"), fit_seconds=("fit_seconds", "mean"),
    ).fillna({"val_pr_auc_std": 0.0}).sort_values("val_pr_auc_mean", ascending=False)

    ranked = agg.drop(index="Dummy (no-skill)", errors="ignore")
    best, runner = ranked.index[0], ranked.index[1]
    gap = float(ranked.loc[best, "val_pr_auc_mean"] - ranked.loc[runner, "val_pr_auc_mean"])
    noise = float(ranked.loc[best, "val_pr_auc_std"] + ranked.loc[runner, "val_pr_auc_std"])
    n_seeds = int(runs["seed"].nunique())
    within_noise = bool(gap <= noise) if n_seeds > 1 else None
    if within_noise is None:
        verdict = "Only one seed was run, so noise could not be estimated."
    elif within_noise:
        verdict = (f"{best} has the highest mean validation PR-AUC, but the gap to {runner} "
                   f"({gap:.4f}) is within the combined seed standard deviation ({noise:.4f}); "
                   "treat them as tied on accuracy. Selected on mean PR-AUC.")
    else:
        verdict = (f"{best} beats {runner} by {gap:.4f} validation PR-AUC, larger than the combined "
                   f"seed standard deviation ({noise:.4f}).")
    selection = {"selected_model": best, "runner_up": runner, "pr_auc_gap": gap,
                 "combined_seed_std": noise, "within_noise": within_noise, "n_seeds": n_seeds,
                 "verdict": verdict}
    return agg, selection


def to_markdown(agg: pd.DataFrame) -> str:
    cols = ["val_pr_auc_mean", "val_pr_auc_std", "val_roc_auc_mean", "precision_at_tuned",
            "recall_at_tuned", "f1_at_tuned", "f1_at_05", "fit_seconds"]
    header = "| Model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    body = "".join(
        f"| {m} | " + " | ".join(f"{agg.loc[m, c]:.4f}" if c != "fit_seconds" else f"{agg.loc[m, c]:.1f}"
                                 for c in cols) + " |\n"
        for m in agg.index)
    return header + body


def positive_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
