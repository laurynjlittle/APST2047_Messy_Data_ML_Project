## Messy Data Machine Learning: Group Project

Fraud, Scams, and their reporting in the Age of AI

---

### Project Workflow & Setup
1. Open the target notebook in Google Colab (`File > Open notebook > GitHub`) or Open directly from GitHub.
2. Run **Section 0 (Setup)** at the top of the notebook to mount Google Drive (`/content/drive/MyDrive/Messy_Data_ML_Group_Project`) and clone/pull the latest repository code.
3. Save progress back to GitHub using **File > Save a copy in GitHub** (or via `git_push()` after saving the active notebook to Drive).

--- 

### Notebook Pipeline

#### `NB0_Messy_Data_Dataset_Assembly.ipynb` — Data Assembly & Ingestion
* **Environment & Storage Initialization:** Mounts shared Google Drive directories (`Data/`, `models/`, `outputs/`) and clones the GitHub repository into the Colab runtime.
* **Raw Data Acquisition:** Pulls and consolidates raw fraud and scam reporting datasets into a unified ingestion pipeline.
* **Master Dataset Export:** Saves the assembled baseline dataset to `Data/` on Google Drive for downstream preprocessing and modeling.

#### `NB1_Messy_Data_Dataset_Preprocessing.ipynb` — Data Cleaning, Feature Engineering, EDA
* **Data Loading & Preprocessing:** Loads the assembled dataset from `Data/` and resolves messy data artifacts (text normalization, missing value imputation, outlier handling, and type standardization). Preliminary visualizations saved to `outputs/`.
* **Exploratory Data Analysis (EDA):** Examines reporting trends, scam categories, temporal shifts, and key predictive signals.
* **Feature Engineering:** Constructs domain-specific and text/tabular features tailored to fraud detection and reporting patterns.

#### `NB2_Messy_Data_Models.ipynb` — Model Training & Evaluation
* **Model Training & Evaluation:** Trains baseline and candidate ML models, evaluates performance metrics, and exports trained artifacts to `models/` and `outputs/`.


---

### Direction 1: Who gets their money back?

Question: among consumers who file a fraud or scam complaint with the CFPB, which factors determine whether the company gives them monetary relief?

#### Data

- Source: CFPB Consumer Complaint Database (public). Raw file 4.3 GB.
- Sample: complaints with Issue = "Fraud or scam", received 2019-01-01 to 2026-06-30, all with a written narrative. Complaints still "In progress" are dropped because their outcome is unknown. Final size: 26,056 complaints.
- Outcome: y = 1 if the company response is "Closed with monetary relief". 7.7% of complaints have y = 1. The rate falls from about 12% in 2020 to about 5% in 2025.
- Train/test split by time: train 2019–2024 (16,384 complaints), test 2025–2026 (9,672 complaints, 5.8% with relief). The test years are never used for training or tuning.
- Removed to prevent leakage: columns that are only known after the company responds (company_response_to_consumer, company_public_response, timely_response?, date sent to company, days to company).

#### Features

Structured features (CFPB columns)
- company (small companies grouped as "Other")
- company group: bank, card issuer, P2P/fintech, money transfer, crypto (keyword rules on the company name)
- state, tags
- narrative length in words
- post_chatgpt: complaint received on or after 2022-11-30

LLM features (Claude Haiku reads each narrative and answers fixed questions)
- who made the payment, payment method, scam type, amount lost, police or FTC report filed, prior claim denied
- payment protection level, derived from payment method: high (credit card), medium (debit card, ACH), low (P2P, wire, crypto, gift card, cash, check), unknown
- amount band: <500, 500–2k, 2k–10k, >10k, not stated
- Validation: 50 complaints labelled by hand and 200 labelled by a stronger Claude model. Haiku agrees with them at Cohen's kappa 0.60–0.86 depending on the question. An open-source model (Qwen3-4B) agreed clearly less and was not used. Labelling all 26,056 narratives with the Batch API cost about $5.30.

Text features (Direction 2)
- dominant NMF topic, VADER compound and negative scores, share of capital letters, number of exclamation marks, number of redacted terms
- optional: 15 NMF topic weights, fitted on the training years only

#### Models

Feature sets

| Set | Features |
|---|---|
| M1 | structured |
| M2 | structured + LLM |
| M3 | structured + text (D2) |
| M4 | structured + LLM + text (D2) |
| M5 | LLM only |
| M6 | M4 without company |
| M7 | M2 without prior claim denied |
| M8 | M2 + repeat complaint flag |
| TF-IDF | full narrative text only |

- Classifiers: logistic regression, lasso, random forest, histogram gradient boosting (HGB). All use balanced class weights.
- Preprocessing: categorical features one-hot encoded (categories with fewer than 20 complaints merged); numeric features median-imputed and standardized.
- Tuning: lasso strength is chosen on 2024 (trained on 2019–2023). Random forest, HGB and TF-IDF are tuned with rolling-year cross-validation: train up to 2021 and validate on 2022, up to 2022 and validate on 2023, up to 2023 and validate on 2024. The test set is scored once at the end.
- Uncertainty: 95% bootstrap confidence intervals (500 resamples of the test set).

#### Metric

The main metric is PR-AUC (average precision).

- Precision: of the complaints the model flags, the share that actually got relief.
- Recall: of the complaints that actually got relief, the share the model flags.
- PR-AUC: average precision over all recall levels. A model that guesses at random scores the positive rate, 0.058 on the test set.

Why PR-AUC: only 5.8% of test complaints get relief. ROC-AUC is based on the false positive rate, whose denominator is the roughly 9,100 complaints without relief, so a model can make many false alarms and still have a high ROC-AUC. In our results the main models all have ROC-AUC between 0.855 and 0.865, while their PR-AUC ranges from 0.19 to 0.26. ROC-AUC is reported next to PR-AUC.

#### Results

Test set 2025–2026. Gap = PR-AUC on the training data minus PR-AUC on the test data; a large gap means overfitting.

| Features | Model | PR-AUC [95% CI] | ROC-AUC | Gap |
|---|---|---|---|---|
| M1 structured | logit | 0.193 [0.170, 0.219] | 0.838 | 0.012 |
| M2 structured + LLM | logit | 0.233 [0.206, 0.265] | 0.858 | 0.027 |
| M3 structured + D2 | logit | 0.215 [0.186, 0.247] | 0.842 | 0.010 |
| M4 structured + LLM + D2 | logit | 0.232 [0.204, 0.262] | 0.859 | 0.034 |
| M5 LLM only | logit | 0.104 [0.089, 0.122] | 0.651 | 0.049 |
| M6 M4 without company | logit | 0.111 [0.097, 0.129] | 0.681 | 0.074 |
| M7 M2 without prior claim denied | logit | 0.226 [0.199, 0.258] | 0.856 | 0.028 |
| M8 M2 + repeat complaint | logit | 0.232 [0.205, 0.265] | 0.859 | 0.029 |
| M2 + 15 NMF topics | logit | 0.245 [0.217, 0.279] | 0.862 | 0.024 |
| M2 structured + LLM | HGB, CV-tuned | 0.251 [0.221, 0.285] | 0.858 | 0.061 |
| M4 structured + LLM + D2 | HGB, CV-tuned | 0.260 [0.230, 0.296] | 0.865 | 0.066 |
| M4 structured + LLM + D2 | random forest | 0.261 [0.230, 0.299] | 0.865 | 0.522 |
| TF-IDF text | logit, CV-tuned (C = 0.3) | 0.241 [0.208, 0.277] | 0.831 | 0.315 |

Findings
- Company matters most. Removing it lowers PR-AUC from 0.232 (M4) to 0.111 (M6). Relief rates differ widely by company, for example PayPal 21% and Zelle and Cash App close to 0%.
- LLM features help. They raise PR-AUC from 0.193 (M1) to 0.233 (M2) with logistic regression. On their own they are weak (0.104, M5).
- Direction 2 text features add little on top of the LLM features. M4 and M2 are within each other's confidence intervals.
- Final prediction model: M4 with CV-tuned HGB, PR-AUC 0.260, about 4.5 times random guessing. Tuning cut the train–test gap of HGB from 0.14–0.25 to about 0.06 with no loss on the test set. Random forest reaches the same test score but overfits strongly (gap 0.522), and TF-IDF also overfits, so neither is used.
- For explanation we use M2 logistic regression; its odds ratios are saved in `d1_odds_ratios_m2_logit.csv`.

#### Order of work

```mermaid
flowchart LR
    A0[D2_0 Census API] --> B[D2_1 Preprocessing]
    A[D0 Assembly] --> B
    A --> C[D1_1 Preprocessing]
    B --> F[D2_2 Semantic Analysis]
    C --> D[D1_2 EDA]
    C --> E[D1_3 LLM Extraction]
    C --> G[INT Combined Models]
    E --> G
    F --> G
```

| Notebook | What it does | Output |
|---|---|---|
| `D2_2_Messy_Data_Semantic_Analysis` | Direction 2: topics, sentiment and text features | `Data/fraud_scam_complaint_data_transformed.csv` |
| `D1_1_Preprocessing` | Fraud/scam filter, outcome, cleaning | `D1 Data/d1_clean.csv` |
| `D1_2_EDA` | Relief rate by year, company and narrative length; leakage check | figures in `outputs/D1 Result/` |
| `D1_3_LLM_Extraction` | LLM labelling, validation and full batch run | `D1 LLM/labels_haiku_all.csv` |
| `INT_Combined_Models` | Joins all features, data checks, models, tuning, odds ratios | `outputs/D1 Result/d1_final_models.csv` and related tables |

Notes
- `D1_1` also saves `test_ids.csv`, a random 25% sample. It is only used to keep those complaints out of the LLM validation samples. Model evaluation uses the time split above.
- In `D2_2` the line that saves `fraud_scam_complaint_data_transformed.csv` is currently commented out; the file on Drive comes from an earlier run.
