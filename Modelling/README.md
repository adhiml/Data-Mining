# Modelling: Random Forest and XGBoost

This folder contains two of the group's five models, used to predict `account_outcome` (Churn, Renew or Upsell).

## Files

| File | What it contains |
|---|---|
| `random_forest.ipynb` | Random Forest: training, tuning, evaluation, feature importance, SLM experiment and LLM interpretation |
| `xgboost.ipynb` | XGBoost: the same steps as Random Forest |
| `model_comparison.ipynb` | Random Forest vs XGBoost side by side, with a cross-validation check and the final choice |

## Setup

Both models use the same setup so they can be compared fairly with the rest of the group:

| Setting | Value |
|---|---|
| Dataset | `Dataset Engineering/customers_churning_dataset_final.csv` |
| Dropped columns | `customer_id`, `recent_ticket_text`, `nps_feedback_comment` |
| Encoding | One-hot on `company_size`, `industry`, `plan_tier`, `churn_driver` |
| Scaling | None (tree-based models do not need it) |
| Split | 80/20, stratified, `random_state=42` (240 test customers) |
| Tuning | GridSearchCV, 5-fold, scored by macro-F1 |
| Metrics | Accuracy, Macro-F1, ROC-AUC (one-vs-rest) |

RMSE was not used because it is a regression metric, and this project is a classification task.

## Best settings

| Model | Settings |
|---|---|
| Random Forest | `n_estimators=400`, `max_depth=12`, `max_features=0.5`, `min_samples_leaf=1` |
| XGBoost | `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8` |

## Results

**Test set**

| Model | Accuracy | Macro-F1 | ROC-AUC | Churn recall |
|---|---|---|---|---|
| Random Forest | 0.733 | 0.728 | 0.895 | 0.603 |
| XGBoost | 0.746 | 0.745 | 0.891 | 0.651 |

**5-fold cross-validation (whole dataset)**

| Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| Random Forest | 0.737 ± 0.021 | 0.735 ± 0.025 | 0.891 ± 0.011 |
| XGBoost | 0.735 ± 0.011 | 0.735 ± 0.015 | 0.890 ± 0.010 |

The majority-class baseline (always predicting Renew) is 47%.

## Key findings

- **Top features:** both models agree that `seat_utilization_pct`, `days_since_last_login` and `monthly_logins` matter most. Customers who use few of their seats and rarely log in tend to churn, while heavy users tend to upgrade.
- **Hardest outcome:** Churn. Most missed churners are predicted as Renew.
- **SLM features:** adding `sentiment_score`, `upsell_intent` and `churn_driver` made no real difference to either model, because the customer comments were generated from the numeric columns.
- **Final choice:** XGBoost. The two models are almost tied in cross-validation, but XGBoost catches more churners and is more stable across folds.

## How to run

The notebooks were run in JupyterLite with the Python (Pyodide) kernel. Each notebook installs its own libraries in the first cell.
Keep the folder structure as it is, because the notebooks load the data from `../Dataset Engineering/`.

## AI usage

Claude (Anthropic) was used to help write the notebook code and to interpret the results (section 11 of each model notebook).
All interpretations were checked against the actual outputs.
