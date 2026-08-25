# ETA Prediction Model Comparison

## Overview

This report summarizes the regression models trained for ETA prediction in [`notebooks/02_model_training.ipynb`](notebooks/02_model_training.ipynb). The models use the prepared, scaled training and validation data. Model selection is based on validation performance because validation results better estimate performance on unseen records.

The reported metrics are:

- **MSE**: Mean squared error. Lower is better.
- **RMSE**: Root mean squared error, in the same units as the ETA target. Lower is better.
- **MAE**: Mean absolute error, in the same units as the ETA target. Lower is better.
- **R²**: Proportion of target variance explained by the model. Higher is better.

## Models

| Model | Main configuration | Role |
|---|---|---|
| Linear Regression | Polynomial features, degree 3, Ridge `alpha=200` | Baseline regression model |
| Decision Tree | `max_depth=12`, `min_samples_leaf=10`, `random_state=42` | Single nonlinear tree |
| Random Forest | 500 trees, `max_features=0.7`, unlimited depth | Bagging ensemble |
| XGBoost | 500 estimators, learning rate `0.03`, max depth `6`, subsample `0.8`, regularization | Boosting ensemble and selected model |

## Validation Results

Values are taken from the executed notebook cells and rounded to four decimal places.

| Model | Train MSE | Validation MSE | Train RMSE | Validation RMSE | Train MAE | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression | 6.3190 | 8.5032 | 2.5138 | 2.9160 | 1.9852 | 2.2827 | 0.9502 |
| Decision Tree | 7.6324 | 11.4632 | 2.7627 | 3.3857 | 2.1065 | 2.5409 | 0.9329 |
| Random Forest | 1.1022 | 8.2471 | 1.0499 | 2.8718 | 0.8190 | 2.2555 | 0.9517 |
| **XGBoost** | **5.6986** | **7.2093** | **2.3872** | **2.6850** | **1.8860** | **2.1281** | **0.9578** |

## Comparison and Interpretation

### Linear Regression

The polynomial Ridge model provides a useful baseline, with a validation RMSE of `2.9160` and validation R² of `0.9502`. Its train-validation MSE gap (`2.1842`, or `34.57%`) suggests reasonable generalization, although it is less accurate than XGBoost.

### Decision Tree

The individual decision tree performs worst on the validation set. It has the highest validation MSE (`11.4632`), validation RMSE (`3.3857`), and validation MAE (`2.5409`), as well as the lowest validation R² (`0.9329`). The train-validation MSE gap is `3.8308` (`50.19%`), which indicates overfitting despite the depth and leaf-size limits.

### Random Forest

The Random Forest achieves an excellent training score but does not transfer that performance to validation data. Its training MSE is only `1.1022`, compared with a validation MSE of `8.2471`. This is the largest gap among the models: `7.1449` (`648.22%`). The result suggests substantial overfitting, so the low training error should not be used to select this model.

### XGBoost

XGBoost produces the best validation results across every tracked metric:

- Lowest validation MSE: `7.2093`
- Lowest validation RMSE: `2.6850`
- Lowest validation MAE: `2.1281`
- Highest validation R²: `0.9578`

It also has the smallest train-validation MSE gap (`1.5107`, or `26.51%`). This indicates the best balance between predictive accuracy and generalization in this experiment.

## Final Test Result

After selecting XGBoost using the validation set, it was evaluated once on the held-out test set:

| Model | Test MSE | Test RMSE | Test MAE |
|---|---:|---:|---:|
| **XGBoost** | **6.8351** | **2.6144** | **2.0670** |

The test RMSE (`2.6144`) and MAE (`2.0670`) are slightly lower than the validation errors, which is consistent with the model maintaining its performance on unseen data.

## Conclusion

**XGBoost is the recommended model for this ETA prediction system.** It achieved the strongest validation performance, the best test results reported in the notebook, and the smallest train-validation MSE gap. The saved model is [`models/xgboost_eta.json`](models/xgboost_eta.json).

The test set was used only after model selection, preserving it as an unbiased final evaluation set for the selected model. The reported error values should be interpreted in the original unit of the ETA target.
