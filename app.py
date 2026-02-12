import streamlit as st
import joblib
import numpy as np

# Load trained model
model = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction App")

st.write("Enter house details below:")

# User inputs
area = st.number_input("Area (in square feet)", min_value=0)
bedrooms = st.number_input("Number of Bedrooms", min_value=0)
bathrooms = st.number_input("Number of Bathrooms", min_value=0)
stories = st.number_input("Number of Stories", min_value=0)
parking = st.number_input("Parking Spaces", min_value=0)

# Predict button
if st.button("Predict Price"):
    features = np.array([[area, bedrooms, bathrooms, stories, parking]])
    prediction = model.predict(features)

    st.success(f"Estimated House Price: {prediction[0]:,.2f}")
