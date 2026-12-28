import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Bengaluru House Price Predictor", page_icon="🏠")

@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "bangalore_price_model.joblib")

model = load_model()
encoder = model.named_steps["pre"].named_transformers_["cat"]
locations, area_types = (list(c) for c in encoder.categories_)

st.title("🏠 Bengaluru House Price Predictor")

location = st.selectbox("Location", locations)
area_type = st.selectbox("Area type", area_types)
total_sqft = st.number_input("Total area (sq ft)", 300, 30000, 1200, step=50)
bhk = st.number_input("BHK", 1, 10, 2)
bath = st.number_input("Bathrooms", 1, 12, 2)
balcony = st.number_input("Balconies", 0, 3, 1)
ready = st.checkbox("Ready to move", value=True)

if st.button("Predict price"):
    if total_sqft / bhk < 300:
        st.error("The area is too small for this many bedrooms.")
    elif bath > bhk + 2:
        st.error("Bathrooms can be at most BHK + 2.")
    else:
        row = pd.DataFrame([{
            "location": location, "area_type": area_type,
            "total_sqft": total_sqft, "bhk": bhk, "bath": bath,
            "balcony": balcony, "ready": int(ready),
        }])
        price = float(np.expm1(model.predict(row))[0])
        st.success(f"Estimated price: ₹{price:,.2f} lakh")
