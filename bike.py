import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Title
st.title("🚀 Bike Price Prediction App")

# Load data
df = pd.read_csv("BIKE DETAILS.csv")

# Preprocessing
df['ex_showroom_price'] = df['ex_showroom_price'].fillna(df['ex_showroom_price'].mean())
df = pd.get_dummies(df, drop_first=True).astype(int)

# Features & Target
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

# Train model
model = LinearRegression()
model.fit(X, y)

# 👉 User Inputs
st.header("Enter Bike Details")

year = st.number_input("Year", min_value=2000, max_value=2025)
km_driven = st.number_input("KM Driven")
ex_showroom_price = st.number_input("Ex-showroom Price")

# Predict Button
if st.button("Predict Price"):

    # Create input with default values
    new_data = pd.DataFrame([X.mean()])

    new_data['year'] = year
    new_data['km_driven'] = km_driven
    new_data['ex_showroom_price'] = ex_showroom_price

    prediction = model.predict(new_data)

    st.success(f"💰 Predicted Price: ₹{int(prediction[0])}")

    st.subheader("Actual vs Predicted")

fig, ax = plt.subplots()

ax.scatter(y, model.predict(X), alpha=0.6)

ax.plot([y.min(), y.max()],
        [y.min(), y.max()],
        color='red', linewidth=2)

ax.set_xlabel("Actual Price")
ax.set_ylabel("Predicted Price")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)

import joblib
joblib.dump(model, "Bike_price_pred.pkl")

model = joblib.load("Bike_price_pred.pkl")