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
| **Renew** | Customer is likely to continue with their current plan. | Maintain customer relationships. |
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

An LLM/SLM is used to analyse customer comments and extract additional features, which are then used in the machine learning models.

## 4. Expected Outcome

The final system aims to help the company identify customers who are likely to cancel, renew or upgrade their subscriptions.

The findings will provide useful insights for the Customer Success and Sales teams to improve customer retention and identify potential business growth opportunities.
