# Model card: FraudGuard 2.0

## Intended use
Rank card transactions by fraud risk in batches so a human fraud analyst can review the riskiest first.
The decision `flag_for_review` means "send to an analyst", not "block the payment".

## Out-of-scope use
- Automatically blocking payments or declining customers without human review.
- Use on data from other banks, countries or years without retraining and re-evaluation.
- Any decision about an individual customer's creditworthiness or identity.

## Training data
Kaggle Credit Card Fraud Detection (ULB): 284,807 transactions by European cardholders over about two days
in 2013; 492 frauds. Features: Time (seconds since the first transaction), V1–V28 (anonymised PCA
components) and Amount (EUR). Split 60/20/20 (train/validation/test), stratified, seed 42.

## Metrics
See `results/metrics.json` and the README results table, generated from the training run. Reported on the
untouched test set: PR-AUC with its no-skill baseline (the fraud rate), ROC-AUC, precision, recall, F1,
confusion matrix, and 95% bootstrap confidence intervals. Accuracy is not used.

## Threshold rationale and cost assumptions
The threshold minimises expected cost on the validation set, subject to analyst capacity:
- missed fraud: loses the transaction Amount (x1.0)
- each alert: 5 analyst minutes at €30/hour = €2.50
- capacity: 500 alerts per day

These are stated assumptions, not measured costs. `results/threshold_analysis.md` and
`results/threshold_sensitivity.csv` show how the chosen threshold moves when they change.

## Known limitations
- V1–V28 are uninterpretable, so SHAP explanations identify latent components, not business reasons.
- Two-day window from 2013; seasonality and new fraud patterns are not represented.
- No transaction feed: scoring is batch-based, and drift monitoring is simulated on the static dataset.
- When SMOTE is used, part of the training data is synthetic. All reported metrics use real, unresampled data.
- About 98 frauds in the test set, so precision and recall estimates are uncertain (see confidence intervals).
