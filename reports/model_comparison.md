# Model comparison and selection

Data: UCI Beijing Multi-Site Air Quality (id 501), up to 2016-02-29. Target: PM2.5 6 hours ahead. Alert threshold: 75 ug/m3.

## Validation results (all candidates)

| Run | Model | val RMSE | val MAE | val R2 | alert recall | alert precision | train time (s) |
|---|---|---|---|---|---|---|---|
| xgboost_tuned | xgboost | 31.035 | 21.083 | 0.576 | 0.783 | 0.697 | 25.8 |
| xgboost | xgboost | 31.048 | 21.022 | 0.575 | 0.783 | 0.697 | 16.0 |
| random_forest | random_forest | 31.383 | 21.418 | 0.566 | 0.783 | 0.690 | 66.3 |
| ridge_regression | ridge_regression | 34.250 | 24.441 | 0.483 | 0.703 | 0.698 | 0.3 |
| baseline_persistence | baseline_persistence | 36.222 | 23.722 | 0.422 | 0.696 | 0.694 | 0.0 |

## Selected model on the untouched test set

Selected: **xgboost_tuned** (xgboost), chosen because it has the lowest validation RMSE.

| Metric | Selected model | Persistence baseline |
|---|---|---|
| test_rmse | 64.246 | 70.008 |
| test_mae | 34.395 | 36.131 |
| test_r2 | 0.621 | 0.550 |
| test_alert_recall | 0.884 | 0.808 |
| test_alert_precision | 0.766 | 0.809 |
| test_alert_f1 | 0.821 | 0.808 |

The selected model's RMSE is 8.2% lower than the persistence baseline.

## Quality gate: PASSED

| Check | Value | Required | Result |
|---|---|---|---|
| min_test_r2 | 0.62116 | >= 0.5 | PASSED |
| rmse_vs_baseline | 0.9177 | <= 0.95 | PASSED |
| min_alert_recall | 0.88376 | >= 0.6 | PASSED |

Registered model version: 1
