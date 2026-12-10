# Audit of FraudGuard 1.0 (fill in before you commit 2.0)

The original dashboard (github.com/Rizariyas-cloud/fraud-detection-dashboard) was not available when 2.0 was
written, so this audit must be done by you. Open the old training notebook or script and answer honestly.
Do not soften the findings: being able to explain what was wrong is a strength in an interview.

| Question | How to check | Finding |
|---|---|---|
| Was SMOTE applied before or after the train/test split? | Find `SMOTE(...).fit_resample`. Is it above or below `train_test_split`? If above, test frauds leaked into training. | _to fill_ |
| Was the 0.97 AUC-ROC computed on resampled data? | Which X and y go into `roc_auc_score`? If they came from the SMOTE output, the score is inflated. | _to fill_ |
| Is "Hour" derived from Time, and how was it labelled in the UI? | Look for `Time / 3600` or `% 24`. The old UI said "Hour of Day", but Time is elapsed seconds, not clock time. | _to fill_ |
| Did the transaction table expose the Class column in the scoring view? | Check the Transaction Monitor table columns. | _to fill_ |
| Other: the sidebar showed AUC-ROC 0.98 while the CV said 0.97 | Was the number hardcoded? | _to fill_ |

## What 2.0 changes
Each issue above is prevented by design in 2.0 and checked by tests: split before resampling, metrics on
untouched test data only, "elapsed-time hour" labelling, no labels in the scoring view, and every reported
number read from `results/metrics.json`.
