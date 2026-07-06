# Credit Risk Prediction Web App (Streamlit)

**Overview:** This lightweight repository is dedicated to the deployment of the tuned XGBoost model. It features a Streamlit web application that allows end-users (e.g., loan officers) to input a prospective client's financial data and receive an instant default risk probability.

### Folder Structure

```text
Credit_Risk_App/
├── app.py
├── requirements.txt
└── model/
    ├── model_xgb_credit_risk.pkl
    └── scaler_credit_risk.pkl

```

### Tech Stack

* **Frontend & Framework:** Streamlit
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** XGBoost, Scikit-Learn
* **Model Serialization:** Joblib

### Setup & Installation

1. Navigate to the `Credit_Risk_App` folder in your terminal.
2. Create a virtual environment (recommended).
3. Install the minimal dependencies by running: `pip install -r requirements.txt`
4. Start the application by running: `streamlit run app.py`

### Testing the App (Stress Test)

To verify that the model correctly identifies high-risk applications, input the following data into the app interface:

* **Loan Amount:** 35,000
* **Annual Income:** 12,000
* **Term:** 60 Months
* **DTI (Debt-to-Income):** 39.0
* **Home Ownership:** RENT
* **Purpose:** small_business

The model should return a high probability of default (BAD) for this profile.