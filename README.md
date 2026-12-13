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

**Research question:** which factors determine whether a fraud/scam victim receives monetary relief from the company (CFPB response "Closed with monetary relief")?
Outcome `y` = 1 for monetary relief (7.7% of 26,056 complaints, 2019-01 to 2026-06). Main metric: PR-AUC on a time split (train 2019–2024, test 2025–2026).

#### Order of work: D1 → D2 → Integration

```mermaid
flowchart LR
    A[NB0 Assembly] --> B[NB1 Preprocessing]
    B --> C[D1_1 Preprocessing]
    C --> D[D1_2 EDA]
    C --> E[D1_3 LLM Extraction]
    B --> F[NB2 Semantic Analysis<br/>Direction 2]
    C --> G[INT Combined Models]
    E --> G
    F --> G
```

| Step | Direction | Notebook | Input | Output |
|---|---|---|---|---|
| 1 | D1 | `D1_1_Preprocessing.ipynb` | `Data/raw_complaint_data.csv` | `D1 Data/d1_clean.csv`, `test_ids.csv` |
| 2 | D1 | `D1_2_EDA.ipynb` | `d1_clean.csv` | figures in `outputs/D1 Result/` |
| 3 | D1 | `D1_3_LLM_Extraction.ipynb` | `d1_clean.csv` | `D1 LLM/labels_haiku_all.csv` |
| 4 | D2 | `NB2_Messy_Data_Semantic_Analysis.ipynb` | `fraud_scam_complaint_data_cleaned.csv` | `fraud_scam_complaint_data_transformed.csv` |
| 5 | D1 + D2 | `INT_Combined_Models.ipynb` | outputs of steps 1, 3, 4 | `d1_final_models.csv`, `d1_final_models_topics.csv`, `d1_odds_ratios_m2_logit.csv` |

#### `D1_1_Preprocessing.ipynb` — Filtering & Outcome
* **Filtering:** Reads the 4.3 GB raw file in chunks and keeps `Issue == "Fraud or scam"` (26,304 complaints, all with narratives).
* **Outcome & Cleaning:** Keeps 2019-01-01 to 2026-06-30, drops "In progress" (outcome unknown), defines `y`, groups small companies into "Other", removes XXXX redactions from the text.
* **Export:** Saves `d1_clean.csv` (26,056 rows) for all later D1 notebooks.

#### `D1_2_EDA.ipynb` — Exploratory Data Analysis
* **Trends:** Relief rate falls from about 12% (2020) to about 5% (2025), which motivates the time split.
* **Leakage & Signals:** Missingness by outcome, relief rate by company (PayPal 21%, Zelle/Cash App near 0%) and by narrative length.

#### `D1_3_LLM_Extraction.ipynb` — LLM Feature Extraction
* **Validation:** 50 hand-labelled and 200 Claude-labelled complaints; Claude Haiku 5.5 agrees with Claude at kappa 0.60–0.86. A free open-source model (Qwen3-4B) was clearly worse and not used.
* **Full Run:** Haiku labels all 26,056 narratives with the Batch API (payment method, who made the payment, scam type, amount lost, police/FTC report, prior claim denied); about $5.30.

#### `INT_Combined_Models.ipynb` — Integration & Final Models
* **Join & Feature Engineering:** Joins D1 structured columns, D1 LLM features and D2 text features on `complaint_id`; removes leakage columns; adds payment-protection tiers, company groups and amount bands.
* **Data Checks:** Hard checks, logic checks, data-flow figure, censoring check, hidden missing values (masked vs not stated), repeated complaints.
* **Models:** Logistic regression, lasso, random forest and HistGradientBoosting on 8 feature sets, plus TF-IDF text and Direction 2's 15 NMF topics; overfitting models tuned with rolling-year cross-validation. Odds ratios from M2 logit.

#### Main results (test 2025–2026, random guessing PR-AUC = 0.058)

| Features | Model | PR-AUC [95% CI] | Train–test gap | Note |
|---|---|---|---|---|
| M1 structured | logit | 0.193 [0.170, 0.219] | 0.012 | baseline |
| M2 structured + LLM | logit | 0.233 [0.206, 0.265] | 0.027 | used to explain (odds ratios) |
| M2 structured + LLM | HGB, CV-tuned | 0.251 [0.221, 0.285] | 0.061 | |
| M3 structured + D2 | logit | 0.215 [0.186, 0.247] | 0.010 | |
| M4 structured + LLM + D2 | logit | 0.232 [0.204, 0.262] | 0.034 | |
| M4 structured + LLM + D2 | HGB, CV-tuned | **0.260** [0.230, 0.296] | 0.066 | final prediction model |
| M4 structured + LLM + D2 | RF | 0.261 [0.230, 0.299] | 0.522 | overfits, not used |
| M2 + 15 NMF topics | logit | 0.245 [0.217, 0.279] | 0.024 | small gain for linear models only |
| M6 = M4 without company | logit | 0.111 [0.097, 0.129] | 0.074 | company is the strongest factor |
| TF-IDF full text | logit, CV-tuned (C = 0.3) | 0.241 [0.208, 0.277] | 0.315 | overfits |

* LLM-extracted features raise PR-AUC from 0.193 (M1) to 0.233 (M2, logit). Direction 2 features add little on top (overlapping CIs).
* Removing the company drops PR-AUC to 0.111: which company handles the complaint matters most.
* Overfitting: RF, HGB and TF-IDF were tuned with rolling-year cross-validation (train ≤2021/≤2022/≤2023, validate 2022/2023/2024; the test years were never used). CV-tuned HGB cuts the train–test gap from 0.14–0.25 to about 0.06 without losing test performance. RF keeps its default setting and still overfits, so it is not used.
