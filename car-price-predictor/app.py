import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).parent


@st.cache_resource
def load_model():
    with open(BASE / "LinearRegressionModel.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "Cleaned_Car_data.csv")


model = load_model()
car = load_data()

# Show only the car names the model was trained with
known_names = model.steps[0][1].transformers_[0][1].categories_[0]
car = car[car["name"].isin(known_names)]

st.set_page_config(page_title="Car Price Predictor")
st.title("Used car price predictor")
st.write("Enter the car details to get an estimated selling price.")

company = st.selectbox("Company", sorted(car["company"].unique()))
name = st.selectbox("Model", sorted(car.loc[car["company"] == company, "name"].unique()))
year = st.selectbox("Year of purchase", sorted(car["year"].unique(), reverse=True))
fuel_type = st.selectbox("Fuel type", sorted(car["fuel_type"].unique()))
kms_driven = st.number_input("Kilometres driven", 0, 500000, 30000, step=1000)

if st.button("Predict price"):
    row = pd.DataFrame(
        [[name, company, year, kms_driven, fuel_type]],
        columns=["name", "company", "year", "kms_driven", "fuel_type"],
    )
    price = model.predict(row)[0]
    if price <= 0:
        st.warning("The model cannot estimate a price for these details. Try a newer year or fewer kilometres.")
    else:
        st.success(f"Estimated price: ₹{price:,.0f}")
