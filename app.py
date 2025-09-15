import streamlit as st
import pandas as pd
import joblib

# --- Page Config ---
st.set_page_config(
    page_title="🍺 Beer Servings Predictor",
    page_icon="🍺",
    layout="centered"
)

# --- Title & Header ---
st.title("🍻 Beer Servings Prediction App")
st.markdown(
    """
    ### Welcome!
    Enter the details below and get an AI-powered prediction of beer servings.  
    Let's see how 🍷, 🥃, and 🍶 consumption connects with 🍺!
    """
)

# --- Load Model ---
model_pipeline = joblib.load("beer_model_pipeline.pkl")

# --- Sidebar ---
st.sidebar.header("⚙️ User Settings")
st.sidebar.info("Adjust the input values below and hit **Predict**.")

# --- Input Section in Columns ---
with st.container():
    col1, col2 = st.columns(2)

    with col1:
        spirit_servings = st.number_input(
            "🥃 Spirit Servings",
            min_value=0, max_value=500, value=50
        )
        country = st.text_input("🌍 Country", "Unknown")

    with col2:
        wine_servings = st.number_input(
            "🍷 Wine Servings",
            min_value=0, max_value=500, value=50
        )
        continent = st.selectbox(
            "🗺️ Continent",
            ["Africa", "Asia", "Europe", "North America", "Oceania", "South America", "Unknown"]
        )

alcohol_litres = st.slider(
    "🍶 Total Litres of Pure Alcohol",
    min_value=0.0, max_value=20.0, value=5.0, step=0.1
)

# --- DataFrame Preparation ---
input_data = pd.DataFrame([{
    "spirit_servings": spirit_servings,
    "wine_servings": wine_servings,
    "total_litres_of_pure_alcohol": alcohol_litres,
    "country": country,
    "continent": continent
}])

# --- Prediction ---
st.markdown("### 🔮 Prediction")
if st.button("Predict Beer Servings", type="primary"):
    prediction = model_pipeline.predict(input_data)[0]
    st.success(f"🍺 Estimated Beer Servings: **{prediction:.2f}**")
    st.balloons()
