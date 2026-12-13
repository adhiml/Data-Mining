# Modelling: Random Forest and XGBoost

This folder contains two of the group's five models, used to predict `account_outcome` (Churn, Renew or Upsell).

## Files

| File | What it contains |
|---|---|
| `random_forest.ipynb` | Random Forest: training, tuning, evaluation, class weighting effect, feature importance, SLM experiment and LLM interpretation |
| `xgboost.ipynb` | XGBoost: the same steps as Random Forest |
| `model_comparison.ipynb` | Random Forest vs XGBoost side by side, with a cross-validation check and the better of the two models |

## Setup

Both models use the same setup so they can be compared fairly with the rest of the group:

| Setting | Value |
|---|---|
| Dataset | `Dataset Engineering/customers_churning_dataset_final.csv` |
| Dropped columns | `customer_id`, `recent_ticket_text`, `nps_feedback_comment` |
| Encoding | One-hot on `company_size`, `industry`, `plan_tier`, `churn_driver` |
| Scaling | None (tree-based models do not need it) |
| Split | 80/20, stratified, `random_state=42` (240 test customers) |
| Class weighting | Balanced (group setting for all models, see below) |
| Tuning | GridSearchCV, 5-fold, scored by macro-F1 |
| Metrics | Accuracy, Macro-F1, ROC-AUC (one-vs-rest) |

RMSE was not used because it is a regression metric, and this project is a classification task.

## Class weighting

Renew is about 47% of customers, while Churn and Upsell are about 26% each. Without any adjustment, a model tends to favour predicting Renew.
The group agreed that every model uses balanced class weights, so mistakes on the smaller classes cost more and all three outcomes count equally. This does not change the data.

- **Random Forest:** Uses `class_weight="balanced"`.
- **XGBoost:** Has no `class_weight` option, so each training customer gets a balanced weight from `compute_sample_weight(class_weight="balanced")`, passed as `sample_weight`. The weights are Churn 1.265, Renew 0.71 and Upsell 1.25.

Effect on the test set (same tuned settings, with and without weighting):

| Model | Churn recall | Renew recall | Upsell recall | Macro-F1 |
|---|---|---|---|---|
| Random Forest, no weighting | 0.635 | 0.796 | 0.719 | 0.730 |
| Random Forest, balanced | 0.730 | 0.726 | 0.828 | 0.757 |
| XGBoost, no weighting | 0.714 | 0.788 | 0.750 | 0.759 |
| XGBoost, balanced | 0.873 | 0.690 | 0.875 | 0.793 |

## Best settings

| Model | Settings |
|---|---|
| Random Forest | `n_estimators=200`, `max_depth=None`, `max_features="sqrt"`, `min_samples_leaf=5`, `class_weight="balanced"` |
| XGBoost | `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `subsample=1.0`, balanced `sample_weight` |

## Results

**Test set (240 customers)**

| Model | Accuracy | Macro-F1 | ROC-AUC | Churn recall |
|---|---|---|---|---|
| Random Forest | 0.754 | 0.757 | 0.897 | 0.730 |
| XGBoost | 0.788 | 0.793 | 0.894 | 0.873 |

**5-fold cross-validation (whole dataset)**

| Model | Accuracy | Macro-F1 | ROC-AUC | Churn recall |
|---|---|---|---|---|
| Random Forest | 0.729 ± 0.011 | 0.734 ± 0.012 | 0.892 ± 0.010 | 0.778 ± 0.057 |
| XGBoost | 0.717 ± 0.014 | 0.722 ± 0.014 | 0.891 ± 0.011 | 0.785 ± 0.054 |

The majority-class baseline (always predicting Renew) is 47%.

## Key findings

- **Top Features:** Both models agree that `seat_utilization_pct`, `days_since_last_login` and `monthly_logins` matter most. Customers who use few of their seats and rarely log in tend to churn, while heavy users tend to upgrade.
- **Class Weighting:** Balanced weights raised Churn and Upsell recall and lowered Renew recall in both models, and macro-F1 also went up.
- **Hardest Outcome:** Renew, with the lowest recall in both models (0.726 for Random Forest and 0.690 for XGBoost). Renew sits between Churn and Upsell, so it gets mixed up with both. The models almost never mix up Churn and Upsell.
- **SLM Features:** Adding `sentiment_score`, `upsell_intent` and `churn_driver` gave only a small gain (accuracy +0.012 for Random Forest and +0.021 for XGBoost), which is about 3 to 5 customers out of 240. The customer comments were generated from the numeric columns, so these features mostly repeat information the models already have.
- **Better of the Two Models:** Random Forest. XGBoost scored higher on the test set, but in 5-fold cross-validation Random Forest had slightly higher accuracy and macro-F1, while ROC-AUC and Churn recall were almost the same. This suggests XGBoost's test set lead was mostly due to a lucky split. The final model for the whole project is chosen in the group comparison of all five models.

## How to run

The notebooks were run in JupyterLite with the Python (Pyodide) kernel. Each notebook installs its own libraries in the first cell.
Keep the folder structure as it is, because the notebooks load the data from `../Dataset Engineering/`.

## AI usage

Claude (Anthropic) was used to help write the notebook code and to interpret the results (section 11 of each model notebook).
I reviewed all the code and text written with Claude to make sure I understood every step, and checked all interpretations against the actual outputs.
