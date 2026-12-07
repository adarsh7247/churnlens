# ChurnLens

A customer churn prediction project. It predicts which e-commerce customers are likely to leave, and how much money is at risk if they do.

## Why I built this
E-commerce companies lose customers without noticing. By the time someone is gone, it's already too late. I wanted to see if I could spot these customers early, using their past behaviour.

## The data
I used the E-Commerce Customer Behavior & Sales 2020–2026 dataset from Kaggle. It has 8,000 customers, and the target is `churned` (1 if the customer left, 0 if they stayed).

Only 8.94% of customers churned (715 out of 8,000), so the data is imbalanced. This matters, because a model that just says "nobody leaves" would still be 91% accurate — and completely useless.

Note: this dataset is synthetic, not real company data.

## What I found in the data (EDA)
- Customers who left ordered less (12.3 vs 17.0 orders), spent less ($1,218 vs $1,592), were inactive for longer (95 vs 56 days), and wrote fewer reviews (2.2 vs 3.3).
- Age and average order value were almost the same for both groups, so they don't really matter.
- Gold members churn the most (9.9%), Silver the least (7.1%).
- The longer someone is inactive, the more likely they are to leave: 7% churn at 0–30 days, 10% at 120+ days.
- Referral brings the most churn (9.9%), Organic Search the least (8.1%).

## Feature engineering
I created 4 new features from the existing columns:
- `tenure_days` — how long the customer has been with us
- `orders_per_month` — orders divided by tenure in months
- `inactive_ratio` — days since last purchase divided by tenure
- `engagement_score` — reviews + wishlist items + newsletter subscription

## Models
I split the data 80/20 (train/test), stratified so both sets have the same 8.94% churn rate. I used `class_weight='balanced'` because of the imbalance.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.653 | 0.159 | 0.671 | 0.257 | 0.699 |
| Random Forest (200 trees) | 0.902 | 0.410 | 0.224 | 0.290 | 0.751 |

Don't look at accuracy alone here. Since 91% of customers stay, accuracy is misleading. ROC-AUC and F1 tell the real story.

### Threshold tuning
The default threshold (0.5) caught only 32 of 143 churners. I tried lower thresholds on the Random Forest:

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.2 | 0.247 | 0.622 | 0.353 |
| **0.3** | **0.322** | **0.518** | **0.397** |
| 0.4 | 0.333 | 0.420 | 0.372 |
| 0.5 | 0.393 | 0.231 | 0.291 |

0.3 worked best — F1 went up to 0.397 and it caught 74 of 143 churners.

## What matters most (feature importance)
Days since last purchase is the strongest signal (0.113), followed by total orders (0.080) and total spend (0.069). What I liked: 3 of my 4 custom features are in the top 6 — orders_per_month, inactive_ratio, and tenure_days. So the feature engineering actually helped.

## Revenue at Risk
Revenue at Risk = churn probability × total spend.

In the test set (1,600 customers), the total revenue at risk is about **$336,000**. The single riskiest customer spends $24,118 with a 24% churn chance — that's **$5,788** at risk from one person.

The point: even a customer with a low churn probability can be worth saving if they spend a lot.

## Try it yourself (Streamlit app)
Enter a customer's details and the app predicts churn probability, revenue at risk, and whether the risk is High or Low.

```bash
py -3.11 -m streamlit run dashboard/app.py 



##Project structure

churnlens/
├── data/                  # Dataset CSVs
├── notebooks/
│   ├── 01-eda.ipynb       # Exploratory analysis
│   └── 02-ml-model.ipynb  # Feature engineering + modelling
├── charts/                # EDA + feature importance charts
├── dashboard/
│   └── app.py             # Streamlit predictor app
├── churn_model.pkl        # Trained Random Forest model
└── README.md



##Tech stack

Python, Jupyter, pandas, scikit-learn, matplotlib, Streamlit