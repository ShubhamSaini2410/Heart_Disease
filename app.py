"""Streamlit front end for the UCI Cleveland classification demo."""
import os

import pandas as pd
import streamlit as st

from model import FEATURES, SOURCE, fit_demo

st.set_page_config(page_title="Heart Disease Classifier Demo")
st.title("Heart Disease Classifier Demo")
st.warning(
    "For education only. This historical-data model is not clinically validated. "
    "Do not enter personal health information or use results for health decisions."
)
st.caption("Use fictional values in the original UCI Cleveland dataset encoding.")
source = os.environ.get("HEART_DATA_PATH") or SOURCE


@st.cache_resource(show_spinner="Training the demo model…")
def prepare_model(data_source):
    return fit_demo(data_source)


with st.form("fictional_example"):
    values = {
        "age": st.number_input("Age (years)", 29, 77, 54),
        "sex": st.selectbox("Sex code (UCI: 0 = female; 1 = male)", [0, 1]),
        "cp": st.selectbox("Chest pain code (UCI)", [1, 2, 3, 4]),
        "trestbps": st.number_input("Resting blood pressure (mm Hg)", 94, 200, 130),
        "chol": st.number_input("Serum cholesterol (mg/dL)", 126, 564, 240),
        "fbs": st.selectbox("Fasting blood sugar above 120 mg/dL (0 = no; 1 = yes)", [0, 1]),
        "restecg": st.selectbox("Resting ECG code (UCI)", [0, 1, 2]),
        "thalach": st.number_input("Maximum heart rate in dataset", 71, 202, 150),
        "exang": st.selectbox("Exercise-induced angina (0 = no; 1 = yes)", [0, 1]),
        "oldpeak": st.number_input("Exercise-induced ST depression (UCI oldpeak)", 0.0, 6.2, 1.0, 0.1),
        "slope": st.selectbox("Peak exercise ST-segment slope code (UCI)", [1, 2, 3]),
        "ca": st.selectbox("Major vessels counted (UCI ca)", [0, 1, 2, 3]),
        "thal": st.selectbox("Thal code (UCI)", [3, 6, 7]),
    }
    submitted = st.form_submit_button("Classify fictional example")

if submitted:
    try:
        model, metrics = prepare_model(source)
    except (OSError, ValueError):
        st.error("The UCI data could not be loaded. See README for the offline CSV option.")
        st.stop()

    row = pd.DataFrame([values], columns=FEATURES, dtype=float)
    label = int(model.predict(row)[0])
    st.write(f"Predicted dataset label: **{label}** (0 = absent label; 1 = present label)")
    with st.expander("Evaluation on one fixed holdout"):
        st.json(metrics)
