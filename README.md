# B2B SaaS Customer Churn & Upsell Prediction

## 1. Project Overview

This project focuses on predicting customer behaviour for a fictional B2B Software-as-a-Service (SaaS) company that provides monthly software subscriptions.

The company offers three subscription plans:

- Basic
- Pro
- Enterprise

Its customers are grouped into three business sizes:

- Small Businesses (SMB)
- Mid-Market
- Enterprise

The company wants to identify customers who may cancel their subscriptions, continue using their current plans, or upgrade to higher plans.

To address this, we simulate a dataset of **1,200 customer records** and develop machine learning models to predict customer outcomes.

## 2. Prediction Objectives

The project uses a multi-class classification approach to predict three possible customer outcomes:

| Outcome | Description | Business Action |
|---|---|---|
| **Churn** | Customer is likely to cancel their subscription. | Prioritise customer retention. |
| **Renew** | Customer is likely to continue using their current plan. | Maintain customer relationships. |
| **Upsell** | Customer is likely to upgrade their subscription. | Recommend higher subscription plans. |

## 3. Dataset Overview

The simulated dataset contains 1,200 customer records with the following information:

| Category | Description | Example Features |
|---|---|---|
| Account Information | Customer's business details. | `company_size`, `industry`, `plan_tier` |
| Financial Information | Subscription and payment details. | `mrr_myr`, `tenure_months`, `discount_pct` |
| Product Usage | How frequently customers use the software. | `monthly_logins`, `seat_utilization_pct`, `days_since_last_login` |
| Customer Support | Customer complaints and support experience. | `tickets_last_90d`, `avg_resolution_hrs`, `nps_score` |
| Customer Feedback | AI-generated customer comments. | `recent_ticket_text`, `nps_feedback_comment` |
| SLM-Extracted Features | Features extracted from customer comments using an SLM. | `sentiment_score`, `churn_driver`, `upsell_intent` |
| Target Variable | The outcome to be predicted. | `account_outcome` |

The dataset combines structured customer information with unstructured text feedback.

An LLM/SLM is used to generate customer comments and extract additional features, which are then used in the machine learning models.

## 4. Dataset Files

| File | Description | Purpose |
|---|---|---|
| `Dataset Engineering/dataset-generation.ipynb` | Notebook containing the dataset generation process and all prompts. | Documentation and reproduction |
| `customers_churning_dataset_step1.csv` | Numeric and categorical columns only. | Intermediate dataset |
| `customers_churning_dataset_with_text.csv` | Step 1 dataset with two generated text columns. | Intermediate dataset |
| `customers_churning_dataset_final.csv` | Complete dataset with three additional SLM-extracted features. | **Final dataset for modelling** |

## 5. Data Dictionary

The final dataset contains **1,200 rows and 19 columns**, with no missing values.

| Column | Type | Description |
|---|---|---|
| `customer_id` | ID | Unique identifier (CUST_0001 to CUST_1200). Drop before modelling. |
| `company_size` | Category | SMB (50%), Mid-Market (35%), Enterprise (15%). |
| `industry` | Category | Tech, Retail, Healthcare, Finance, Education or Manufacturing. |
| `plan_tier` | Category | Basic, Pro or Enterprise. Larger companies generally tend to buy higher plans. |
| `mrr_myr` | Numeric | Monthly recurring revenue in MYR (RM49–RM1,830). |
| `tenure_months` | Integer | Customer subscription duration (1–72 months). |
| `discount_pct` | Numeric | Discount fraction (0–0.25). |
| `monthly_logins` | Integer | Monthly customer logins (0–154). |
| `seat_utilization_pct` | Numeric | Proportion of purchased seats in use (0.05–1.00). |
| `days_since_last_login` | Integer | Days since the last login (0–50). |
| `tickets_last_90d` | Integer | Support tickets submitted in the last 90 days (0–13). |
| `avg_resolution_hrs` | Numeric | Average ticket resolution time in hours (1–49.5). |
| `nps_score` | Integer | Net Promoter Score (0–10). |
| `account_outcome` | Target | Renew (47.0%), Upsell (26.7%) or Churn (26.3%). |
| `recent_ticket_text` | Text | AI-generated customer support message. |
| `nps_feedback_comment` | Text | AI-generated customer feedback comment. |
| `sentiment_score` | Integer | SLM-extracted sentiment: -1 (Negative), 0 (Neutral), +1 (Positive). |
| `upsell_intent` | Binary | Indicates interest in additional seats, API limits or upgrades (0 or 1). |
| `churn_driver` | Category | Main issue identified in the support message. |

## 6. Dataset Generation Process

The dataset was generated in three main stages.

### 6.1 Numerical and Categorical Data Generation

- Generated using a fixed random seed (`42`).
- Two hidden variables, `growth_momentum` and `friction`, influence customer usage, support activity, NPS and account outcomes.
- Customer outcomes are determined using churn and upsell scores with additional random noise.
- These hidden variables are not included in the final dataset.

### 6.2 Customer Text Generation

Two text columns were generated using LLMs:

- `recent_ticket_text`
- `nps_feedback_comment`

The generated text is based on numerical and categorical information, including support tickets, resolution time, seat utilisation, NPS, industry and subscription plan.

The LLM does not receive or use `account_outcome` during text generation.

| Customer Records | Model | Purpose |
|---|---|---|
| CUST_0001–CUST_0080 | Gemini (`gemini-3.8-flash`) | Generate customer support messages and feedback comments. |
| CUST_0081–CUST_1200 | gemma2:2b (Ollama) | Generate customer support messages and feedback comments. |

**Special handling:** Customers with zero support tickets receive the fixed message:

`No support tickets submitted in the last 90 days.`

### 6.3 SLM Feature Extraction

The `gemma2:2b` model extracts three additional features from the generated customer text.

- Temperature is set to `0`.
- Extraction is restricted to predefined answer choices.
- Python rules are applied after extraction to handle specific cases, such as customers with no support tickets and customers requesting additional seats or upgrades.

## 7. SLM-Extracted Features

| Feature | Source Text | Possible Values | Description |
|---|---|---|---|
| `sentiment_score` | `nps_feedback_comment` | -1, 0, +1 | Identifies negative, neutral or positive sentiment. |
| `upsell_intent` | `recent_ticket_text` | 0, 1 | Identifies requests for additional seats, API limits or subscription upgrades. |
| `churn_driver` | `recent_ticket_text` | `product_issues`, `integration_problems`, `slow_support`, `setup_difficulty`, `none` | Identifies the main issue mentioned in the support message, not a prediction of churn. |

### 7.1 Feature Distribution

**Sentiment Score**

| Value | Meaning | Count |
|---|---|---:|
| -1 | Negative | 520 |
| 0 | Neutral | 172 |
| +1 | Positive | 508 |

**Upsell Intent**

| Value | Count |
|---|---:|
| 1 (Positive) | 79 |

**Churn Driver**

| Category | Count |
|---|---:|
| `none` | 437 |
| `product_issues` | 357 |
| `integration_problems` | 201 |
| `setup_difficulty` | 176 |
| `slow_support` | 29 |

### 7.2 Additional Python Rules

- Customers with no support tickets are assigned `churn_driver = none` and `upsell_intent = 0`.
- Customers asking about additional seats or upgrades are assigned `churn_driver = none`.

### 7.3 Feature Validation

A manual check of 64 rows was conducted. NPS score bands were used as a rough reference for sentiment, rather than verified human labels.

- **Sentiment:** 88% agreement.
- **Upsell intent:** Correctly identified 7 out of 8 seat-related requests, with no false positives.

## 8. Modelling Guidelines

Use the following guidelines for the machine learning modelling stage.

### 8.1 Dataset Preparation

- **Dataset:** `customers_churning_dataset_final.csv`
- **Target variable:** `account_outcome`
- **Drop:** `customer_id`, `recent_ticket_text` and `nps_feedback_comment`.
- The three SLM-extracted features already provide text-derived information. TF-IDF can be explored as an additional experiment.

### 8.2 Feature Encoding and Scaling

- Apply one-hot encoding to `company_size`, `industry`, `plan_tier` and `churn_driver`.
- Alternatively, `company_size` and `plan_tier` can be treated as ordinal variables.
- Scale numerical features when using Logistic Regression, k-NN and MLP.
- Tree-based models do not require feature scaling.

### 8.3 Model Evaluation

- Use stratified train-test splits or cross-validation.
- Set `random_state = 42`.
- Report:
  - Accuracy
  - Macro-F1
  - ROC-AUC (one-vs-rest)
  - Confusion matrix

### 8.4 Initial Model Performance

An initial untuned evaluation produced the following approximate accuracy:

| Model | Accuracy |
|---|---:|
| Decision Tree | 69% |
| Logistic Regression | 73% |
| Random Forest | 73% |

The majority-class baseline is approximately **47%**.

### 8.5 Additional Experiment

Compare model performance with and without the three SLM-extracted features.

Initial testing showed that these features did not improve accuracy. This result is worth reporting as part of the experiment.

## 9. Known Limitations

1. **Feature Redundancy:** The SLM features partly restate numerical information because the generated text is based on the original numerical columns.

2. **Different Text Generation Sources:** The first 80 rows were generated using Gemini, while the remaining 1,120 rows were generated using gemma2:2b. Gemini-generated rows contain more seat-related requests (19% compared to 5%).

3. **Zero-Ticket Inconsistency:** Among the first 80 rows, 15 customers have zero support tickets but still contain generated ticket text.

4. **Rare Upsell Intent:** Only 79 rows have `upsell_intent = 1`. Of these, 70 belong to the Upsell category. However, the feature identifies only around 22% of all Upsell customers (70 out of 320).

5. **Imbalanced Churn Drivers:** `slow_support` has only 29 rows. Consider merging it with `product_issues` if a model struggles to learn this category.

6. **SLM Extraction Errors:** The features were extracted using a 2B parameter model, so some classification errors are expected.

7. **Duplicate Comments:** Seven duplicate comments exist in the dataset and have been retained.

8. **Text Reproducibility:** LLM-generated text is not exactly reproducible. Use the committed CSV files instead of regenerating the dataset.

## 10. Reproducing the Dataset

The original dataset generation environment used:

| Dependency | Version |
|---|---|
| Python | 3.15 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| Ollama | 0.40.19 |
| Model | gemma2:2b |

To prepare the local Ollama model:

```bash
ollama pull gemma2:2b
```

**Note:**
- The Gemini generation section requires a personal API key.
- Feature extraction takes approximately 2.5 hours.
- For consistent modelling results, use the committed final CSV instead of regenerating the dataset.

## 11. AI Usage Declaration

The following AI tools were used during dataset development:

| AI Tool | Usage |
|---|---|
| Gemini (`gemini-3.8-flash`) | Generated the first 80 pairs of customer support messages and NPS feedback comments. |
| gemma2:2b (Ollama, local) | Generated the remaining 1,120 pairs of customer text and extracted the three additional features. |
| Claude Code | Assisted with writing and testing the dataset generation and feature extraction code, including prompts. |

All prompts used during dataset generation and feature extraction are available in `Dataset Engineering/dataset-generation.ipynb`.

## 12. Expected Outcome

The final system aims to help the company identify customers who are likely to cancel, renew or upgrade their subscriptions.

The findings will provide useful insights for the Customer Success and Sales teams to improve customer retention and identify potential business growth opportunities.
