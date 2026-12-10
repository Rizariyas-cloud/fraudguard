# Model comparison (validation set)

No-skill PR-AUC baseline = validation prevalence = 0.00174

| Model | val_pr_auc_mean | val_pr_auc_std | val_roc_auc_mean | precision_at_tuned | recall_at_tuned | f1_at_tuned | f1_at_05 | fit_seconds |
|---|---|---|---|---|---|---|---|---|
| XGBoost (class-weighted) | 0.8269 | 0.0023 | 0.9725 | 0.9582 | 0.7710 | 0.8545 | 0.8236 | 1.2 |
| Random Forest (balanced) | 0.7925 | 0.0038 | 0.9651 | 0.8612 | 0.7710 | 0.8135 | 0.8022 | 6.8 |
| XGBoost + SMOTE | 0.7911 | 0.0024 | 0.9659 | 0.9394 | 0.7778 | 0.8508 | 0.6438 | 1.6 |
| Logistic Regression (balanced) | 0.6807 | 0.0000 | 0.9747 | 0.8256 | 0.7172 | 0.7676 | 0.1119 | 0.1 |
| Dummy (no-skill) | 0.0017 | 0.0000 | 0.5000 | 0.0017 | 1.0000 | 0.0035 | 0.0000 | 0.0 |

**Selection:** XGBoost (class-weighted) beats Random Forest (balanced) by 0.0345 validation PR-AUC, larger than the combined seed standard deviation (0.0061).
