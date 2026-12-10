# Interview notes

Numbers below are filled automatically from `results/metrics.json` by `make report`. Learn them, but more
importantly, be able to explain *why* each one is what it is.

## Key numbers from my run
<!-- KEYNUMBERS:START -->
- Selected model: **XGBoost (class-weighted)** (SMOTE: False)
- Selection: XGBoost (class-weighted) beats Random Forest (balanced) by 0.0345 validation PR-AUC, larger than the combined seed standard deviation (0.0061).
- Test PR-AUC **0.872** (95% CI 0.808–0.928) vs no-skill baseline 0.00172; ROC-AUC 0.981
- Threshold **0.0500**, chosen on validation by minimum expected cost within 500 alerts/day
- At that threshold on test: precision 0.607, recall 0.867 (TP 85, FP 55, FN 13)
- Test set contains only 98 frauds, hence the wide confidence intervals
- Expected cost €5,452/day vs €26,613/day with no model
- Simulated drift (vs training reference): 6 of 6 windows fired the retraining trigger (6 data drift, 0 performance)
<!-- KEYNUMBERS:END -->

## 1. Why is accuracy the wrong metric here?
Only about 0.17% of transactions are fraud. A model that never flags anything is 99.8% accurate and catches
no fraud. I report PR-AUC, which focuses on the fraud class, together with its no-skill baseline (equal to the
fraud rate), plus precision and recall at the threshold actually used.

## 2. What leakage did you avoid, and how did you prove it?
I split first, then fitted the scaler and SMOTE on the training split only, compared models and chose the
threshold on validation only, and scored the test set once at the end. `tests/test_data.py` checks that the
splits do not overlap, that prevalence is the same in every split, that the scaler's means equal the training
means, and that resampling leaves the test set unchanged. If SMOTE ran before the split, synthetic copies of
test frauds would leak into training and inflate the score.

## 3. Why this model over the alternatives?
See the key numbers: the selection rule is the highest mean validation PR-AUC across three seeds. I also check
whether the gap to second place is larger than the seed-to-seed variation; if it is not, I say they are tied
and mention fit time and explainability as tie-breakers.

## 4. Did SMOTE help?
I compared XGBoost with class weighting against XGBoost with SMOTE. Check the comparison table: if class
weighting matches or beats SMOTE, I prefer it because it adds no synthetic data and trains faster.

## 5. How did you choose the threshold?
Not at 0.5 and not by maximising F1. I swept thresholds on validation and computed, for each, alerts per day,
recall, precision and expected cost: missed fraud costs its amount, each alert costs €2.50 of analyst time,
and alerts must fit a capacity of 500 a day. I picked the lowest-cost threshold within capacity.

## 6. What would change that threshold?
Cheaper reviews or more analysts push it lower (more alerts, more fraud caught); costlier reviews or less
capacity push it higher. `results/threshold_sensitivity.csv` shows the chosen threshold under different
assumptions.

## 7. How should an analyst read the explanations?
Each score shows the three features that moved it most, with SHAP values in log-odds. V1–V28 are anonymised
PCA components, so the explanation says which latent component raised the risk, not a business reason. With
real features (merchant, country, device), the same method would give reasons an analyst could act on.

## 8. Why are the confidence intervals so wide?
The test set holds only about 98 frauds. Missing or catching a few changes recall by several points, so I
report 95% bootstrap intervals that resample frauds and non-frauds separately.

## 9. How does monitoring work?
It is simulated: I cut the test set into time windows and compare each with the first using PSI per feature
(Time excluded, since it differs by design) and a KS test on the score distribution. Retraining is triggered
if any feature's PSI exceeds 0.2 or a window's PR-AUC drops more than 0.10. Windows hold few frauds, so the
PR-AUC check is noisy; with real traffic I would use larger windows and delayed labels from chargebacks.

## 10. How would you productionise this for real?
- Score transactions as they arrive through the API, with latency targets and autoscaling.
- Log every score, decision and explanation for audit.
- Collect delayed labels (chargebacks, analyst outcomes) to measure live precision and recall.
- Monitor drift and alert volume daily; retrain on a schedule and when the trigger fires, with a champion vs
  challenger comparison before switching models.
- Version data, model and threshold together, and keep a human in the loop for blocking decisions.
