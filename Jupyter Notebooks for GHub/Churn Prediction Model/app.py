import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
import sys



st.set_page_config(page_title="Churn Prediction App")
MODEL_PATH = Path(__file__).parent / "churn_model.pkl"


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
model = artifact["model"]
options = artifact["options"]  # category values taken from your training data

st.title("Churn Prediction App")
st.divider()
st.write("Please enter the values and hit the predict button for getting a prediction.")
st.divider()

age = st.number_input("Enter age", min_value=18, max_value=100, value=40, step=1)
tenure = st.number_input("Enter Tenure (months)", min_value=0, max_value=120, value=25, step=1)
monthly_charges = st.number_input("Enter Monthly Charge", min_value=0.0, value=50.0, step=1.0)
gender = st.selectbox("Enter the Gender", options["Gender"])
contract_type = st.selectbox("Enter the Contract Type", options["ContractType"])
internet_service = st.selectbox("Enter the Internet Service", options["InternetService"])
tech_support = st.selectbox("Enter Tech Support", options["TechSupport"])

# TotalCharges is always Tenure x MonthlyCharges in the training data
total_charges = tenure * monthly_charges
st.caption(f"Total Charges (calculated): {total_charges:,.2f}")

st.divider()

if st.button("Predict!"):
    input_df = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "ContractType": contract_type,
        "InternetService": internet_service,
        "TotalCharges": total_charges,
        "TechSupport": tech_support,
    }])

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.error(f"This customer is likely to churn (probability: {proba:.1%})")
    else:
        st.success(f"This customer is likely to stay (churn probability: {proba:.1%})")