import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train_models import train_models


MODEL_PATH = os.path.join("models", "Logistic_Regression.pkl")
SCALER_PATH = os.path.join("models", "scaler.pkl")
FEATURES = ["hours", "attendance", "previous_marks", "sleep"]



def ensure_artifacts() -> tuple:
    """Load trained artifacts, or train them once if missing."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        data = load_data()
        X_train, _, y_train, _ = preprocess_data(data)
        train_models(X_train, y_train)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler



def predict_result(model, scaler, hours, attendance, marks, sleep):
    input_df = pd.DataFrame(
        [[hours, attendance, marks, sleep]],
        columns=FEATURES,
    )
    scaled = scaler.transform(input_df)

    pred = int(model.predict(scaled)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(scaled)[0][1])

    return pred, proba


st.set_page_config(page_title="Student Pass Predictor", page_icon="🎓", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=DM+Serif+Display:ital@0;1&display=swap');

    .stApp {
        background: radial-gradient(circle at 20% 10%, #fff6dd 0%, #f9efe4 28%, #eceff8 58%, #dce8ef 100%);
        font-family: 'Space Grotesk', sans-serif;
    }

    .card {
        background: rgba(255, 255, 255, 0.78);
        border: 1px solid rgba(11, 28, 54, 0.15);
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 14px 32px rgba(30, 45, 80, 0.12);
        backdrop-filter: blur(4px);
    }

    h1, h2, h3 {
        font-family: 'DM Serif Display', serif !important;
        color: #0b1c36;
    }

    .subtitle {
        color: #274267;
        font-size: 1.02rem;
        margin-bottom: 0.8rem;
    }

    .pass {
        background: #e7f8e8;
        border: 1px solid #3f9a56;
        color: #1d5f2f;
        border-radius: 12px;
        padding: 12px 14px;
        font-weight: 700;
    }

    .fail {
        background: #fde8e8;
        border: 1px solid #c75757;
        color: #8c1f1f;
        border-radius: 12px;
        padding: 12px 14px;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='card'>", unsafe_allow_html=True)
st.title("Student Pass Predictor")
st.markdown(
    "<div class='subtitle'>Enter student study and attendance details to predict pass or fail.</div>",
    unsafe_allow_html=True,
)

model, scaler = ensure_artifacts()

col1, col2 = st.columns(2)
with col1:
    hours = st.slider("Study Hours", 0.0, 12.0, 6.0, 0.5)
    attendance = st.slider("Attendance (%)", 0.0, 100.0, 80.0, 1.0)
with col2:
    marks = st.slider("Previous Marks", 0.0, 100.0, 70.0, 1.0)
    sleep = st.slider("Sleep Hours", 0.0, 12.0, 7.0, 0.5)

if st.button("Predict Result", use_container_width=True):
    pred, proba = predict_result(model, scaler, hours, attendance, marks, sleep)

    if pred == 1:
        st.markdown("<div class='pass'>Prediction: PASS ✅</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='fail'>Prediction: FAIL ❌</div>", unsafe_allow_html=True)

    if proba is not None:
        st.write(f"Pass probability: {proba * 100:.2f}%")

st.markdown("</div>", unsafe_allow_html=True)
