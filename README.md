
# Bank Loan Approval & Financial Risk Modelling

End-to-end statistical analysis and machine learning pipeline for **Statistical Thinking for Data Science** (University of Technology Sydney). This project models parallel **loan approval classification** (`LoanApproved`) and **financial risk score regression** (`RiskScore`) across 20,000 synthetic loan applications, paired with a four-tier portfolio segmentation strategy and an interactive Streamlit dashboard.

## Team Members

- **Dominique Daval-Santos**
- **Ishani Bondade**
- **Chaemin Jin**
- **Niki Miyake**
- **Silvia Qian Yi Chin**
- **Ngoc Quynh Nhi Nguyen**
- **Harshini Girish Mitra**

## Interactive Dashboard Preview

### Dashboard Overview

![Dashboard Overview](screenshots/Dashboard_Overview.png)

### Threshold Simulation

![Threshold Simulation](screenshots/Threshold_Simulation.png)

## Dataset

- **Records & Features:** `20,000` loan applications across `36` raw variables covering credit behaviour, financial profile, loan details, demographics, and lifestyle (`0` missing values, `0` duplicates).
- **Processed Dataset (`data/Cleaned_loan_data.csv`):** `20,000` rows × `22` engineered and log-transformed features ready for modelling (`MonthlyDisposableIncome`, `DebtToAssetRatio`, `Log_MonthlyIncome`, `Log_AnnualIncome`, `Log_NetWorth`, `Log_MonthlyLoanPayment`, `Log_TotalAssets`, `Log_SavingsAccountBalance`, etc.).
- **Targets:**
  - `LoanApproved` (Binary Classification — `23.9%` approved, `76.1%` declined)
  - `RiskScore` (Continuous Regression — range `28.8` to `84.0`, mean `50.77`)

## Key Methodology & Results

- **Preprocessing & Leakage Prevention:** Applied 1st/99th percentile Winsorisation fitted strictly on training folds, Variance Inflation Factor (`VIF <= 5`) multicollinearity filtering, and separate task-specific feature selection (`mutual_info_classif` for classification; `mutual_info_regression` with log-transformed skewed predictors for regression).
- **Classification (`LoanApproved`):**
  - **XGBoost Classifier** (`scale_pos_weight = 3.18`, threshold `0.532`): **F1-Score = 0.822**, **AUROC = 0.967**, Recall = `0.847`, Precision = `0.798`
  - **Logistic Regression** (`class_weight = 'balanced'`, threshold `0.664`): **F1-Score = 0.821**, **AUROC = 0.965**
  - **Top Approval Drivers:** `MonthlyDisposableIncome` (`33.0%` importance), `TotalDebtToIncomeRatio`, and `LoanDuration`
- **Regression (`RiskScore`):**
  - **XGBoost Regressor:** **R² = 0.916**, **RMSE = 2.29**, **MAE = 1.42**
  - **OLS Linear Model (Interpretability):** **R² = 0.797** with verified residual diagnostics
  - **Random Forest Regressor:** **R² = 0.762**, **RMSE = 3.84**
  - **Top Risk Drivers:** `BankruptcyHistory` (`48.8%` importance) and `PreviousLoanDefaults`
- **Portfolio Risk Segmentation:** Strong inverse correlation (`r = -0.77`) between `RiskScore` and `LoanApproved` supports a 4-tier automated screening framework (`Low < 40`, `Medium 40–50`, `High 50–60`, `Very High > 60`), estimated to reduce manual underwriting review load by **40–60%**.

## Repository Structure

```text
employee-loan-risk-modelling/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── Cleaned_loan_data.csv
├── notebooks/
│   └── Loan_Approval_Model.ipynb
└── screenshots/
    ├── Dashboard_Overview.png
    └── Threshold_Simulation.png
```

## Getting Started

### Running in Google Colab

1. Open `notebooks/Loan_Approval_Model.ipynb` in **Google Colab**.
2. To launch the interactive **Bank Loan Intelligence Dashboard** in the final cell:
   - Add your free [ngrok](https://ngrok.com) authtoken in Colab **Secrets** (key icon in the left sidebar) under the name `NGROK_TOKEN` and enable **Notebook access**.
   - Run all cells and open the printed `Dashboard URL`.

### Running Locally

1. Clone the repository and install dependencies:

   ```bash
   git clone https://github.com/IshaniBondade/loan_approval_risk_model.git
   cd loan_approval_risk_model
   pip install -r requirements.txt
   ```

2. Launch Jupyter / VS Code to run `notebooks/Loan_Approval_Model.ipynb`.
