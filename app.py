from pathlib import Path
import pickle
import keras
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Balance Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(155deg, #090e1a 0%, #161b33 52%, #0b1120 100%);
            color: #e2e8f0;
        }
        .hero-box {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(129, 140, 248, 0.28);
            border-radius: 16px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1rem;
        }
        .hero-box h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            color: #a5b4fc;
        }
        .hero-box p {
            margin: 0.3rem 0 0 0;
            color: #94a3b8;
        }
        .pred-highlight {
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.22), rgba(14, 165, 233, 0.16));
            border: 1px solid rgba(129, 140, 248, 0.55);
            border-radius: 14px;
            padding: 1.25rem;
            text-align: center;
            margin-bottom: 0.9rem;
        }
        .pred-highlight .lbl {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #c7d2fe;
        }
        .pred-highlight .amt {
            font-size: 2.3rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0.25rem 0;
        }
        .pred-highlight .sub {
            font-size: 0.78rem;
            color: #7dd3fc;
        }
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, #4f46e5 0%, #0284c7 100%);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 700;
        }
        div[data-testid="stButton"] > button,
        div[data-testid="stFormSubmitButton"] > button {
            border-radius: 10px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

GENDER_MAP = {"Male": 0.0, "Female": 1.0}
STUDENT_MAP = {"No": 0.0, "Yes": 1.0}
MARRIED_MAP = {"No": 0.0, "Yes": 1.0}
ETHNICITY_MAP = {"African American": 0.0, "Asian": 1.0, "Caucasian": 2.0}

DEFAULTS = {
    "income": 45.0,
    "limit": 4700.0,
    "rating": 350.0,
    "cards": 3.0,
    "age": 55.0,
    "education": 13.0,
    "gender": "Female",
    "student": "No",
    "married": "Yes",
    "ethnicity": "Caucasian",
    "csv_input": "",
    "prediction": None,
    "last_inputs": None,
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def get_annn_path() -> Path | None:
    app_dir = Path(__file__).resolve().parent
    for candidate in (app_dir / "ANNN.pkl", Path.cwd() / "ANNN.pkl"):
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    return None


@st.cache_resource(show_spinner=False)
def load_annn_model(model_path_str: str):
    target = Path(model_path_str).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"ANNN.pkl not found at: {target}")
    _ = keras.config.backend()
    with open(target, "rb") as f:
        return pickle.load(f)


def parse_ten_floats(raw_text: str):
    raw = (raw_text or "").strip()
    if not raw:
        return None
    parts = [x.strip() for x in raw.split(",") if x.strip()]
    if len(parts) != 10:
        return "Please enter 10 comma-separated numbers."
    try:
        return [float(x) for x in parts]
    except ValueError:
        return "All 10 comma-separated values must be numeric."


def apply_vals_to_state(vals):
    st.session_state.income = float(vals[0])
    st.session_state.limit = float(vals[1])
    st.session_state.rating = float(vals[2])
    st.session_state.cards = float(vals[3])
    st.session_state.age = float(vals[4])
    st.session_state.education = float(vals[5])
    st.session_state.gender = {v: k for k, v in GENDER_MAP.items()}.get(float(vals[6]), "Female")
    st.session_state.student = {v: k for k, v in STUDENT_MAP.items()}.get(float(vals[7]), "No")
    st.session_state.married = {v: k for k, v in MARRIED_MAP.items()}.get(float(vals[8]), "Yes")
    st.session_state.ethnicity = {v: k for k, v in ETHNICITY_MAP.items()}.get(float(vals[9]), "Caucasian")


def reset_fields():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# Update widget-bound session keys BEFORE widgets are created
status_msg = None
warn_msg = None

if st.session_state.get("_trigger_csv_apply"):
    st.session_state["_trigger_csv_apply"] = False
    parsed = parse_ten_floats(st.session_state.get("csv_input", ""))
    if isinstance(parsed, str):
        warn_msg = parsed
    elif isinstance(parsed, list):
        apply_vals_to_state(parsed)
        status_msg = "Applied 10 comma-separated values to the form."

st.markdown(
    '<div class="hero-box">'
    "<h1>💳 Credit Balance Predictor</h1>"
    "<p>Enter customer details to estimate credit card balance using ANNN.pkl.</p>"
