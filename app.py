from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model" / "insurance.pkl"


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


st.set_page_config(page_title="Insurance Charges Predictor", page_icon="💊")
st.title("Insurance Charges Predictor")
st.write("Enter the details below to predict estimated medical insurance charges.")

model = load_model()

age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1, format="%.2f")
children = st.number_input("Children", min_value=0, max_value=10, value=0, step=1)

sex = st.selectbox("Sex", ["female", "male"])
smoker = st.selectbox("Smoker", ["no", "yes"])
region = st.selectbox("Region", ["northeast", "northwest", "southeast", "southwest"])

if st.button("Predict"):
    input_data = pd.DataFrame(
        [
            {
                "age": age,
                "bmi": bmi,
                "children": children,
                "sex_male": 1 if sex == "male" else 0,
                "smoker_yes": 1 if smoker == "yes" else 0,
                "region_northwest": 1 if region == "northwest" else 0,
                "region_southeast": 1 if region == "southeast" else 0,
                "region_southwest": 1 if region == "southwest" else 0,
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Insurance Charges: ${prediction:,.2f}")
