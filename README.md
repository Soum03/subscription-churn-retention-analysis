# Subscription Churn and Retention Analysis

An end-to-end analytics project on a **synthetic** subscription dataset (15,000 customers). It finds where revenue is lost to churn, what is linked to churn, and which active customers to look at first.

## Key findings
- **31.9%** of customers churned. That is **$257.7k of $885.7k** monthly recurring revenue (29.1%), about **$3.09M a year**.
- **Monthly contracts** churn at 47.7% versus 19.7% for yearly, and hold 66% of lost revenue.
- **2024 signups** churn far more (49.7% vs about 23%). The contract mix explains only about 6 of the 27 points. Monthly-contract 2024 signups alone are 42% of lost revenue.
- Logistic regression: higher satisfaction and a yearly contract are linked to much lower churn (odds ratio 0.24 each). Each extra support ticket nearly doubles the odds (1.92).
- Prediction using only plan and contract information: **ROC-AUC 0.74, PR-AUC 0.54** on a held-out test set. Adding behaviour fields gives 0.97, which looks too good. Their timing relative to churn is unknown, so they are treated as possible leakage and left out of the main model.
- 3,678 active customers in the High-risk band hold about **$195.5k** of monthly revenue (31% of active revenue).

## Project steps
| Step | File |
|---|---|
| 1. Data cleaning and exploratory analysis | `notebooks/01_EDA.ipynb`, `reports/EDA_Findings_Report.docx` |
| 2. Statistical analysis (logistic regression, odds ratios) | `notebooks/02_Statistical_Analysis.ipynb` |
| 3. Prediction workflow (leakage check, tuned models, calibration, threshold) | `notebooks/03_Prediction_Workflow.ipynb` |
| 4. Full written report with revenue impact | `reports/Churn_Project_Report.docx` |
| 5. Power BI dashboard (data, build guide, previews) | `dashboard/` |

## Dashboard
Page previews are in `dashboard/screenshots/`. The Power BI data is `dashboard/Churn_PowerBI_Data_Pack.xlsx` and the build steps (with DAX) are in `dashboard/Power_BI_Build_Guide.docx`.

![Overview](dashboard/screenshots/preview_page1_overview.png)

## Data
- `data/raw/` original synthetic file. 
- `data/processed/customer_churn_cleaned.csv` cleaned data with year and month columns and churn as Yes/No.
- `data/processed/customers_scored.csv` one row per customer with a cross-validated risk score, used by the dashboard.

## How to run
Everything is included, so no editing is needed.
- **Locally or in Jupyter:** download the repo, open a notebook from the `notebooks/` folder and run all cells. They find the data in `data/` on their own. Install libraries with `pip install -r requirements.txt`.
- **Kaggle or Colab:** upload the notebook and the CSV files from `data/` (the raw file for notebook 01, `customer_churn_cleaned.csv` for notebooks 02 and 03), then run all cells. The notebooks search the usual folders for the files.
- Run the notebooks in order 01, 02, 03. Random seed is 42.

## Limitations
- The data is synthetic, so results describe simulated customers, not a real company.
- Churn is a status with **no churn date**. Risk bands show where to look, not when customers will leave.
- Revenue figures use `monthly_charges`. "Lost" revenue is realised, and the $625k/year what-if is an upper bound, not a forecast.
- Behaviour fields (satisfaction, tickets, last login) may be recorded after churn, so they describe churners but are not proven early warnings.

## Tools
Python (pandas, statsmodels, scikit-learn, matplotlib), Excel, Power BI, Word.
