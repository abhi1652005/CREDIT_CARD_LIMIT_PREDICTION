from pathlib import Path
import pickle
import keras
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Balance Predictor", page_icon="💳", layout="wide")

st.markdown(
    """
    <style>
        .stApp { background: linear-gradient(150deg, #07131a 0%, #0d2230 55%, #060e14 100%); color: #f1f5f9; }
        .hdr { background: rgba(20, 184, 166, 0.08); border: 1px solid rgba(45, 212, 191, 0.25); border-radius: 16px; padding: 1.25rem 1.6rem; margin-bottom: 1.25rem; }
        .hdr h1 { margin: 0; font-size: 1.9rem; color: #5eead4; }
        .hdr p { margin: 0.3rem 0 0 0; color: #94a3b8; }
        .res-box { background: rgba(20, 184, 166, 0.14); border: 1px solid #2dd4bf; border-radius: 16px; padding: 1.6rem; text-align: center; margin-bottom: 1rem; }
        .res-lbl { font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; color: #99f6e4; }
        .res-val { font-size: 2.5rem; font-weight: 800; color: #ffffff; margin: 0.3rem 0; }
        .res-sub { font-size: 0.78rem; letter-spacing: 0.1em; color: #5eead4; }
        .tile { background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 12px; padding: 0.65rem; text-align: center; }
        .tile-n { font-size: 1.1rem; font-weight: 800; color: #2dd4bf; }
        .tile-l { font-size: 0.75rem; color: #94a3b8; }
        div[data-testid="stFormSubmitButton"] > button { background: linear-gradient(90deg, #0d9488, #0284c7); color: #fff; font-weight: 700; border: none; border-radius: 10px; width: 100%; }
        div[data-testid="stButton"] > button { background: rgba(15, 23, 42, 0.9); color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.3); border-radius: 10px; width: 100%; }
    </style>
    """,
    unsafe_allow_html=True,
)

GENDER_MAP = {"Male": 0.0, "Female": 1.0}
STUDENT_MAP = {"No": 0.0, "Yes": 1.0}
MARRIED_MAP = {"No": 0.0, "Yes": 1.0}
ETHNICITY_MAP = {"African American": 0.0, "Asian": 1.0, "Caucasian": 2.0}

DEFAULTS = {"income": 45.0, "limit": 4700.0, "rating": 350.0, "cards": 3.0, "age": 55.0, "education": 13.0, "gender": "Female", "student": "No", "married": "Yes", "ethnicity": "Caucasian", "csv_str": "", "pred": None}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def get_model_path():
    for name in ("ANNN.pkl"):
        p = Path(name)
        if p.exists():
            return str(p)
    return None


@st.cache_resource
def load_model(path: str):
    _ = keras.config.backend()
    with open(path, "rb") as f:
        return pickle.load(f)


def set_vals(arr):
    st.session_state.income, st.session_state.limit, st.session_state.rating, st.session_state.cards, st.session_state.age, st.session_state.education = arr[:6]
    st.session_state.gender = {v: k for k, v in GENDER_MAP.items()}.get(arr[6], "Female")
    st.session_state.student = {v: k for k, v in STUDENT_MAP.items()}.get(arr[7], "No")
    st.session_state.married = {v: k for k, v in MARRIED_MAP.items()}.get(arr[8], "Yes")
    st.session_state.ethnicity = {v: k for k, v in ETHNICITY_MAP.items()}.get(arr[9], "Caucasian")


def parse_csv():
    raw = st.session_state.get("csv_str", "").strip()
