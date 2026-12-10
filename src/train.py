"""Runs the whole pipeline and writes every reported number from the actual run.

    python -m src.train            # full run on data/raw/creditcard.csv
    python -m src.train --quick    # fast smoke run (fewer seeds and trees)

Order matters and is the leakage control:
  split -> scaler fit on train -> compare models on val -> threshold on val -> test ONCE at the end.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src import constants as C
from src.data import days_covered, fit_scaler, load_raw, save_splits, split, transform
from src.drift import drift_report
from src.explain import make_explainer, positive_shap, save_global_plots, save_waterfalls
from src.metrics import bootstrap_ci, evaluate
from src.models import compare, positive_proba, summarise, to_markdown
from src.threshold import choose, cost_row, no_model_cost_per_day, sensitivity, sweep


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _save_curves(y_val, p_val, y_test, p_test, threshold, out_dir) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y_val, p_val)
    plt.figure(figsize=(6, 4))
    plt.plot(thr, prec[:-1], label="Precision")
    plt.plot(thr, rec[:-1], label="Recall")
    plt.axvline(threshold, ls="--", c="k", label=f"Chosen threshold {threshold:.3f}")
    plt.xlabel("Threshold"); plt.ylabel("Score"); plt.title("Precision and recall vs threshold (validation)")
    plt.legend(); plt.tight_layout(); plt.savefig(out_dir / "precision_recall_vs_threshold_val.png", dpi=130)
    plt.close("all")

    prec, rec, _ = precision_recall_curve(y_test, p_test)
    base = float(np.mean(y_test))
    plt.figure(figsize=(6, 4))
    plt.plot(rec, prec, label="Selected model")
    plt.axhline(base, ls="--", c="grey", label=f"No-skill baseline ({base:.5f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curve (test)")
    plt.legend(); plt.tight_layout(); plt.savefig(out_dir / "pr_curve_test.png", dpi=130)
    plt.close("all")


def run(df: pd.DataFrame | None = None, quick: bool = False) -> dict:
    started = time.perf_counter()
    np.random.seed(C.SEED)
    for d in (C.ARTIFACTS, C.RESULTS, C.FIGURES, C.DEMO_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ---------------- Phase 1: data
    if df is None:
        df = load_raw()
    total_days = days_covered(df)
    s = split(df, C.SEED)
    scaler = fit_scaler(s.X_train)                       # train only
    Xtr, Xval, Xte = transform(scaler, s.X_train), transform(scaler, s.X_val), transform(scaler, s.X_test)
    save_splits(s, scaler)
    val_days = total_days * len(s.X_val) / len(df)      # the val split is a random 20% of ~2 days
    test_days = total_days * len(s.X_test) / len(df)
    dataset = {
        "n_rows": int(len(df)), "n_fraud": int(df[C.TARGET].sum()),
        "prevalence": float(df[C.TARGET].mean()), "days_covered": float(total_days),
        "splits": {name: {"rows": int(len(y)), "frauds": int(y.sum()), "prevalence": float(y.mean())}
                   for name, y in (("train", s.y_train), ("val", s.y_val), ("test", s.y_test))},
    }
    _log(f"Data: {dataset['n_rows']:,} rows, {dataset['n_fraud']} frauds, {total_days:.2f} days")

    # ---------------- Phase 2: model comparison (validation only)
    seeds = (C.SEED,) if quick else C.MODEL_SEEDS
    runs, fitted = compare(Xtr, s.y_train, Xval, s.y_val, seeds=seeds, quick=quick)
    agg, selection = summarise(runs)
    runs.to_csv(C.RESULTS / "model_comparison_runs.csv", index=False)
    agg.to_csv(C.RESULTS / "model_comparison.csv")
    (C.RESULTS / "model_comparison.md").write_text(
        "# Model comparison (validation set)\n\n"
        f"No-skill PR-AUC baseline = validation prevalence = {s.y_val.mean():.5f}\n\n"
        + to_markdown(agg) + f"\n**Selection:** {selection['verdict']}\n")
    best_name = selection["selected_model"]
    model = fitted[best_name]                             # the seed-42 fit of the selected model
    uses_smote = bool(runs.loc[runs["model"] == best_name, "uses_smote"].iloc[0])
    _log(f"Selected: {best_name}. {selection['verdict']}")

    # ---------------- Phase 3: cost-sensitive threshold (validation only)
    p_val = positive_proba(model, Xval)
    amount_val = s.X_val["Amount"].to_numpy()
    sweep_df = sweep(s.y_val, p_val, amount_val, val_days)
    sweep_df.to_csv(C.RESULTS / "threshold_sweep.csv", index=False)
    chosen = choose(sweep_df)
    threshold = float(chosen["threshold"])
    baseline_val = no_model_cost_per_day(s.y_val, amount_val, val_days)
    sens = sensitivity(s.y_val, p_val, amount_val, val_days)
    sens.to_csv(C.RESULTS / "threshold_sensitivity.csv", index=False)
    pd.DataFrame({"y": s.y_val.to_numpy(), "prob": p_val, "Amount": amount_val}).to_csv(
        C.RESULTS / "val_predictions.csv.gz", index=False)
    (C.RESULTS / "threshold_analysis.md").write_text(
        "# Threshold analysis (validation set)\n\n"
        "## Stated assumptions\n"
        f"- Missed fraud costs its own Amount x {C.FRAUD_LOSS_MULTIPLIER}\n"
        f"- Each alert costs {C.REVIEW_MINUTES} analyst minutes x EUR {C.ANALYST_HOURLY_COST_EUR}/hour "
        f"= EUR {C.COST_PER_REVIEW:.2f}\n"
        f"- Analyst capacity: {C.DAILY_REVIEW_CAPACITY} alerts per day\n"
        f"- Validation split represents {val_days:.3f} days of traffic\n\n"
        "## Decision\n"
        f"- Chosen threshold: **{threshold:.4f}** (lowest expected cost within capacity)\n"
        f"- Alerts per day: {chosen['alerts_per_day']:.1f}; recall {chosen['recall']:.3f}; "
        f"precision {chosen['precision']:.3f}\n"
        f"- Expected cost per day: EUR {chosen['total_cost_per_day']:,.2f} "
        f"(fraud loss {chosen['fraud_loss_per_day']:,.2f} + review {chosen['review_cost_per_day']:,.2f})\n"
        f"- No-model baseline (every fraud lost): EUR {baseline_val:,.2f} per day\n\n"
        "## What would change the answer\n"
        "Chosen threshold under different review costs and capacities "
        "(see threshold_sensitivity.csv):\n\n" + sens.to_markdown(index=False) + "\n")
    _log(f"Threshold {threshold:.4f}: recall {chosen['recall']:.3f}, {chosen['alerts_per_day']:.0f} alerts/day")

    # ---------------- Final evaluation: the test set is used here, once
    p_test = positive_proba(model, Xte)
    test_metrics = evaluate(s.y_test, p_test, threshold)
    test_metrics["ci95"] = bootstrap_ci(s.y_test, p_test, threshold, n_boot=200 if quick else 1000)
    test_cost = cost_row(s.y_test, p_test, s.X_test["Amount"].to_numpy(), threshold, test_days)
    test_metrics["cost_per_day"] = {k: test_cost[k] for k in (
        "alerts_per_day", "fraud_loss_per_day", "review_cost_per_day", "total_cost_per_day")}
    test_metrics["no_model_cost_per_day"] = no_model_cost_per_day(
        s.y_test, s.X_test["Amount"].to_numpy(), test_days)
    pd.DataFrame({"Time": s.X_test["Time"].to_numpy(), "Amount": s.X_test["Amount"].to_numpy(),
                  "y": s.y_test.to_numpy(), "prob": p_test}).to_csv(
        C.RESULTS / "test_predictions.csv.gz", index=False)
    _save_curves(s.y_val, p_val, s.y_test, p_test, threshold, C.FIGURES)
    _log(f"Test PR-AUC {test_metrics['pr_auc']:.4f} (baseline {test_metrics['pr_auc_no_skill_baseline']:.5f})")

    # ---------------- Phase 4: explainability
    background = Xtr.sample(min(200, len(Xtr)), random_state=C.SEED)
    explainer = make_explainer(model, background)
    save_global_plots(explainer, Xval.sample(min(2000, len(Xval)), random_state=C.SEED), C.FIGURES)

    # demo batch for the scoring view: test rows, enriched with known frauds, labels REMOVED
    rng = np.random.default_rng(C.SEED)
    test_idx = s.X_test.index.to_numpy()
    fraud_idx = test_idx[s.y_test.to_numpy() == 1]
    legit_idx = test_idx[s.y_test.to_numpy() == 0]
    pick = np.concatenate([rng.choice(legit_idx, min(2000, len(legit_idx)), replace=False),
                           rng.choice(fraud_idx, min(40, len(fraud_idx)), replace=False)])
    rng.shuffle(pick)
    demo = s.X_test.loc[pick, C.FEATURES].reset_index(drop=True)
    demo.to_csv(C.DEMO_DIR / "demo_batch.csv", index=False)
    demo_scaled = transform(scaler, demo)
    demo_prob = positive_proba(model, demo_scaled)
    demo_shap = positive_shap(explainer, demo_scaled)
    joblib.dump({"prob": demo_prob, "shap": demo_shap}, C.ARTIFACTS / "shap_demo.joblib", compress=3)
    top = np.argsort(-demo_prob)[:5]
    save_waterfalls(explainer, demo_scaled.iloc[top], demo.iloc[top], C.FIGURES)

    # ---------------- Phase 7: simulated drift (test set in time order)
    from sklearn.metrics import average_precision_score
    drift = drift_report(s.X_train, p_val, float(average_precision_score(s.y_val, p_val)),
                         s.X_test, s.y_test, p_test)
    drift.to_csv(C.RESULTS / "drift.csv", index=False)

    # ---------------- bundle + metrics
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics = {
        "generated_at": trained_at, "model_version": C.MODEL_VERSION, "quick_run": quick,
        "dataset": dataset,
        "selection": selection,
        "selected_model": {"name": best_name, "uses_smote": uses_smote},
        "threshold": {
            "value": threshold, "chosen_on": "validation",
            "method": "minimum expected cost subject to analyst capacity",
            "val_recall": float(chosen["recall"]), "val_precision": float(chosen["precision"]),
            "val_alerts_per_day": float(chosen["alerts_per_day"]),
            "val_total_cost_per_day": float(chosen["total_cost_per_day"]),
            "val_no_model_cost_per_day": baseline_val,
            "assumptions": {"cost_per_review_eur": C.COST_PER_REVIEW, "review_minutes": C.REVIEW_MINUTES,
                            "analyst_hourly_cost_eur": C.ANALYST_HOURLY_COST_EUR,
                            "fraud_loss_multiplier": C.FRAUD_LOSS_MULTIPLIER,
                            "daily_review_capacity": C.DAILY_REVIEW_CAPACITY},
        },
        "test": test_metrics,
        "drift": {"simulated": True, "windows": int(len(drift)),
                  "windows_with_retrain_trigger": int(drift["retrain_trigger"].sum()),
                  "windows_with_drift_flag": int(drift["drift_flag"].sum()),
                  "windows_with_performance_flag": int(drift["performance_flag"].sum()),
                  "reference": "training split (data drift), validation (scores and PR-AUC)",
                  "min_window_frauds": C.MIN_WINDOW_FRAUDS,
                  "psi_threshold": C.PSI_THRESHOLD, "pr_auc_drop_tolerance": C.PRAUC_DROP_TOLERANCE},
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    (C.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({
        "model": model, "scaler": scaler, "features": C.FEATURES, "threshold": threshold,
        "model_name": best_name, "uses_smote": uses_smote, "model_version": C.MODEL_VERSION,
        "trained_at": trained_at, "background": background,
        "metrics": {"test_pr_auc": test_metrics["pr_auc"],
                    "test_pr_auc_baseline": test_metrics["pr_auc_no_skill_baseline"],
                    "test_roc_auc": test_metrics["roc_auc"], "test_precision": test_metrics["precision"],
                    "test_recall": test_metrics["recall"], "test_f1": test_metrics["f1"]},
    }, C.BUNDLE_PATH, compress=3)
    _log(f"Done in {metrics['runtime_seconds']} s. Results in {C.RESULTS}, model in {C.BUNDLE_PATH}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate FraudGuard 2.0")
    parser.add_argument("--quick", action="store_true", help="fast smoke run (1 seed, fewer trees)")
    args = parser.parse_args()
    run(quick=args.quick)


if __name__ == "__main__":
    main()
