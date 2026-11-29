# Model comparison and selection

Data: UCI Beijing Multi-Site Air Quality (id 501), up to 2017-02-28. Target: PM2.5 6 hours ahead. Alert threshold: 75 ug/m3.

## Validation results (all candidates)

| Run | Model | val RMSE | val MAE | val R2 | alert recall | alert precision | train time (s) |
|---|---|---|---|---|---|---|---|
| xgboost_tuned | xgboost | 49.386 | 27.992 | 0.631 | 0.808 | 0.711 | 56.1 |
| xgboost | xgboost | 50.256 | 28.263 | 0.618 | 0.806 | 0.712 | 22.5 |
| random_forest | random_forest | 51.416 | 28.713 | 0.600 | 0.804 | 0.705 | 182.1 |
| ridge_regression | ridge_regression | 51.928 | 30.126 | 0.592 | 0.763 | 0.712 | 0.8 |
| baseline_persistence | baseline_persistence | 57.861 | 31.060 | 0.494 | 0.728 | 0.730 | 0.0 |

## Selected model on the untouched test set

Selected: **xgboost_tuned** (xgboost), chosen because it has the lowest validation RMSE.

| Metric | Selected model | Persistence baseline |
|---|---|---|
| test_rmse | 54.047 | 61.302 |
| test_mae | 31.417 | 35.078 |
| test_r2 | 0.661 | 0.564 |
| test_alert_recall | 0.857 | 0.780 |
| test_alert_precision | 0.771 | 0.779 |
| test_alert_f1 | 0.812 | 0.779 |

The selected model's RMSE is 11.8% lower than the persistence baseline.

## Quality gate: PASSED

| Check | Value | Required | Result |
|---|---|---|---|
| min_test_r2 | 0.6612 | >= 0.5 | PASSED |
| rmse_vs_baseline | 0.8816 | <= 0.95 | PASSED |
| min_alert_recall | 0.857 | >= 0.6 | PASSED |

Registered model version: 2
