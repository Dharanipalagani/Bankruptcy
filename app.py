# 📦 Import libraries
import streamlit as st
import pandas as pd
import joblib

# ✅ Load the saved logistic regression model
model = joblib.load("logistic_model.pkl")

# 🧾 Title and Description
st.title("💼 Bankruptcy Prediction App")
st.write("Predict whether a company is likely to go bankrupt based on financial data.")

# 📥 Create input fields for user data
st.header("Enter Company Financial Details")

# Example input fields (replace with your actual feature names)
industrial_risk = st.number_input("Industrial Risk", min_value=0.0, max_value=1.0, step=0.1)
management_risk = st.number_input("Management Risk", min_value=0.0, max_value=1.0, step=0.1)
financial_flexibility = st.number_input("Financial Flexibility", min_value=0.0, max_value=1.0, step=0.1)
credibility = st.number_input("Credibility", min_value=0.0, max_value=1.0, step=0.1)
competitiveness = st.number_input("Competitiveness", min_value=0.0, max_value=1.0, step=0.1)
operating_risk = st.number_input("Operating Risk", min_value=0.0, max_value=1.0, step=0.1)

# 📊 Create a DataFrame for prediction
input_data = pd.DataFrame({
    'industrial_risk': [industrial_risk],
    'management_risk': [management_risk],
    'financial_flexibility': [financial_flexibility],
    'credibility': [credibility],
    'competitiveness': [competitiveness],
    'operating_risk': [operating_risk]
})

# 🧮 Predict button
if st.button("Predict Bankruptcy Risk"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] 

    if prediction == 'bankruptcy' or prediction == 1:
        st.error(f"⚠️ The company is likely to go BANKRUPT! (Risk Probability: {probability:.2f})")
    else:
        st.success(f"✅ The company is FINANCIALLY STABLE. (Risk Probability: {probability:.2f})")
