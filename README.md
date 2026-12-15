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

Which factors determine whether a fraud/scam complaint to the CFPB ends with monetary relief? Methods and results are in the report; this section only maps each notebook to its part of the work.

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

| Notebook | Part of the report | Main output |
|---|---|---|
| `D1_1_Preprocessing` | Data cleaning: fraud/scam filter, outcome, text cleaning | `D1 Data/d1_clean.csv` |
| `D1_2_EDA` | Exploratory data analysis | figures in `outputs/D1 Result/` |
| `D1_3_LLM_Extraction` | LLM feature extraction and validation | `D1 LLM/labels_haiku_all.csv` |
| `D2_2_Messy_Data_Semantic_Analysis` | Direction 2: topics and sentiment features | `Data/fraud_scam_complaint_data_transformed.csv` |
| `INT_Combined_Models` | Feature engineering, models, results and figures | tables and figures in `outputs/D1 Result/` |

`INT_Combined_Models` steps

| Step | Content |
|---|---|
| 0 | Setup |
| 1 | Join D1, LLM and D2 features; feature engineering; time split |
| 2–3 | Hard checks and logic checks |
| 4–5 | Data flow, hidden missing values, repeated complaints |
| 6 | Models M1–M8 + TF-IDF (logit, lasso, random forest, HGB) |
| 6b | Rolling-year cross-validation (tuned HGB) |
| 7 | Direction 2's 15 NMF topic weights as features |
| 8 | Odds ratios (M2 logit) |
| 9 | All-results table and odds ratios with 95% CI |
| 10 | PR and ROC curves with the final model |
| 11 | Relief by company and payment method, LLM agreement, overfitting check |
| 12 | Complaints vs relief rate by company |
| 13 | Before vs after ChatGPT |
| 14 | SHAP for the final model |
| 15 | Tuned HGB for M1 and M3 |
| 16 | Model evaluation table (figure) |
| 17 | Complaints that mention AI |
| 18 | Scam types over time |
