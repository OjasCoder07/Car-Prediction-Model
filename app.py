import streamlit as st
import joblib
import numpy as np
import pandas as pd

model = joblib.load("notebooks/car_price_model.pkl")
scaler = joblib.load("notebooks/scaler.pkl")
columns = joblib.load("notebooks/columns.pkl")

st.title("🚗 Car Price Prediction")

present_price = st.number_input("Present Price (in lakhs)", 0.0, 50.0, 5.0)
kms_driven = st.number_input("Kms Driven", 0, 500000, 30000)
owner = st.selectbox("Owner (previous owners)", [0, 1, 2, 3])
car_age = st.number_input("Car Age (years)", 0, 30, 5)
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

if st.button("Predict Price"):
    input_dict = {
        'Present_Price': present_price,
        'Kms_Driven': kms_driven,
        'Owner': owner,
        'Car_Age': car_age,
        'Fuel_Type_Diesel': 1 if fuel_type == "Diesel" else 0,
        'Fuel_Type_CNG': 1 if fuel_type == "CNG" else 0,
        'Seller_Type_Individual': 1 if seller_type == "Individual" else 0,
        'Transmission_Manual': 1 if transmission == "Manual" else 0,
    }
    input_df = pd.DataFrame([input_dict])
    input_df = input_df.reindex(columns=columns, fill_value=0)  # match training column order exactly

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    prediction = max(prediction, 0.1)
    st.success(f"Predicted Selling Price: ₹{prediction:.2f} lakhs")
    if kms_driven > 150000 or car_age > 12 or present_price > 25:
        st.warning("⚠️ These inputs are outside the typical range of the training data — prediction may be unreliable.")