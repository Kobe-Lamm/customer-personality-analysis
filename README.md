# Marketing Campaign Response Prediction

Predicting which customers will respond to a marketing campaign, so the business contacts only the profitable ones instead of everyone.

**Headline:** Contacting every customer loses money (profit: **[−3,0__]**). Targeting the customers my model flags reaches **[__]%** of responders and turns the campaign into a profit of **[__]**.

---

## Business problem

A retail company runs direct marketing campaigns. Each contact costs **3** and each customer who responds brings in **11**, so a contact only pays off when the chance of a response is above 3 ÷ 11 ≈ **27%**. Only about **[15]%** of customers respond, so contacting everyone loses money.

**Question:** Which customers should the company contact in its next campaign to maximise profit?

- **Task:** binary classification (target = `Response`, 1 = accepted the most recent campaign)
- **Success metric:** campaign profit, supported by ROC-AUC and PR-AUC. Accuracy is misleading here, because predicting "no" for everyone is already ~85% accurate.

## Dataset

[Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) (Kaggle): 2,240 customers × 29 columns, tab-separated.

| Group | Columns |
|---|---|
| Demographics | `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`, `Teenhome` |
| Relationship | `Dt_Customer` (sign-up date), `Recency` (days since last purchase), `Complain` |
| Spending (2 years) | `MntWines`, `MntFruits`, `MntMeatProducts`, `MntFishProducts`, `MntSweetProducts`, `MntGoldProds` |
| Purchases by channel | `NumWebPurchases`, `NumCatalogPurchases`, `NumStorePurchases`, `NumDealsPurchases`, `NumWebVisitsMonth` |
| Campaigns | `AcceptedCmp1`–`AcceptedCmp5` (earlier campaigns), `Response` (target) |
| Economics | `Z_CostContact` = 3, `Z_Revenue` = 11 |

## Project structure

```
customer-personality-analysis/
├── data/
│   ├── raw/                 # marketing_campaign.csv (original, never edited)
│   └── processed/           # cleaned data and scored customer list
├── notebooks/               # analysis notebook(s)
├── images/                  # charts used in this README
├── requirements.txt
└── README.md
```

## Method

The project follows the CRISP-DM process.

1. **Problem definition:** framed the goal as profit, and calculated the "contact everyone" baseline.
2. **Data cleaning:**
   - Filled [24] missing `Income` values with the median (robust to outliers)
   - Removed an income outlier (666,666) and impossible birth years (before 1900)
   - Merged junk marital statuses ("Alone" → Single; dropped "YOLO" and "Absurd") and merged "2n Cycle" into Master
   - Converted `Dt_Customer` to a date, and dropped `ID` and the two constant columns
   - [__] rows removed in total ([2,240] → [__])
3. **Feature engineering**, based on the RFM framework (Recency, Frequency, Monetary):
   - Life stage: `Age`, `Children`, `Is_Parent`, `Living_With`
   - Loyalty and value: `Tenure_days`, `Total_Spend`, `Total_Purchases`
   - Past behaviour: `Prev_Accepted` (earlier campaigns accepted; allowed because they happened before the target campaign)
   - Shopping style: `Avg_Order_Value`, `Deal_Ratio`, `Web_Ratio`, `Wine_Share`
4. **Exploratory data analysis:** response rates by customer group, responder vs non-responder comparisons, campaign performance, correlations.
5. **Customer segmentation:** K-means clustering on scaled behavioural features. *k* chosen with the elbow method and silhouette score.
6. **Modelling:**
   - Stratified 80/20 train/test split, with preprocessing in a scikit-learn `Pipeline` to prevent data leakage
   - Compared logistic regression, random forest and gradient boosting with 5-fold cross-validation
   - Used `class_weight="balanced"` for the imbalanced target
7. **Evaluation:**
   - Chose the profit-maximising decision threshold using out-of-fold predictions on the training set
   - Evaluated once on the held-out test set: ROC-AUC, PR-AUC, confusion matrix, cumulative gains and profit
8. **Interpretation:** permutation importance, plus logistic regression coefficients for the direction of each effect.

## Key findings

1. **Past behaviour is the strongest signal.** Customers who accepted 2+ earlier campaigns responded at **[__]%**, compared with **[__]%** for those who accepted none.
2. **Recent buyers respond far more.** Customers who bought in the last 20 days responded at **[__]%**, compared with **[__]%** for those who last bought 81–100 days ago.
3. **Responders are bigger spenders.** Their median spend is **[__]**, about **[__]×** that of non-responders, and their median income is higher (**[__]** vs **[__]**).
4. **Customers without children respond more:** **[__]%** compared with **[__]%** for parents.
5. **The last campaign was the most successful:** **[__]%** acceptance, compared with **[__]–[__]%** for earlier campaigns. Campaign 2 almost completely failed (**[__]%**).

## Customer segments

| Segment | Size | Response rate | Profile | Suggested action |
|---|---|---|---|---|
| [Name, e.g. "Affluent big spenders"] | [__] | [__]% | [high income, high spend, few children] | [premium offers, prioritise contact] |
| [Name] | [__] | [__]% | [__] | [__] |
| [Name] | [__] | [__]% | [__] | [__] |
| [Name] | [__] | [__]% | [__] | [__] |

## Model results

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Logistic regression | [__] | [__] |
| Random forest | [__] | [__] |
| Gradient boosting | [__] | [__] |

**Chosen model:** [__]. **Test set:** ROC-AUC [__], PR-AUC [__].

**Most important features:** [__], [__], [__]. These agree with the EDA findings above.

## Business impact (test set)

| Strategy | Customers contacted | Responders reached | Profit |
|---|---|---|---|
| Contact everyone | [__] | [__] (100%) | [__] |
| Model targeting (threshold [__]) | [__] | [__] ([__]%) | [__] |

Contacting the top 20% of customers by model score reaches **[__]%** of all responders.

## Recommendations

1. **Target customers who have accepted earlier campaigns first.** They are the most reliable responders.
2. **Contact customers soon after a purchase,** while recency is low.
3. **Tailor offers by segment:** [e.g. premium products for affluent spenders, discounts for deal hunters].
4. **Find out why Campaign 2 failed** before repeating its approach.

## Limitations

- Based on a single historical campaign and about 2,200 customers. The currency and time period aren't stated.
- The model predicts *who responds*, not who responds *because of* the campaign. Measuring that would need a control group and uplift modelling.
- Correlations found in EDA are not causal. For example, spending and responding may both be driven by income.

## Next steps

- Hyperparameter tuning, and SHAP for per-customer explanations
- A Streamlit app that scores an uploaded customer list and returns a ranked call list
- Repeating the approach on the larger UCI Bank Marketing dataset

## How to run

```bash
git clone [repo-url]
cd customer-personality-analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `marketing_campaign.csv` from Kaggle into `data/raw/`, then run the notebook(s) in `notebooks/` from top to bottom.

## Tools

Python · pandas · NumPy · Matplotlib · seaborn · scikit-learn · Jupyter
