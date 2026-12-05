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
            background: radial-gradient(circle at top, #1e1b4b 0%, #0b1021 55%, #070a14 100%);
            color: #e2e8f0;
        }
        .header-wrap {
            text-align: center;
            margin-bottom: 1.5rem;
        }
        .status-badge {
            display: inline-block;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #6ee7b7;
            padding: 0.25rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        .main-title {
            font-size: 2.3rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0;
        }
        .sub-title {
            color: #94a3b8;
            font-size: 1rem;
            margin-top: 0.35rem;
        }
        .sec-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #f8fafc;
            border-left: 4px solid #6366f1;
            padding-left: 0.65rem;
            margin-bottom: 1rem;
        }
        .pred-card {
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.9), rgba(15, 23, 42, 0.98));
            border: 1px solid rgba(99, 102, 241, 0.4);
            border-radius: 16px;
            padding: 1.75rem 1.25rem;
            text-align: center;
            margin-bottom: 1.1rem;
        }
        .pred-eyebrow {
            font-size: 0.75rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #94a3b8;
            font-weight: 700;
        }
        .pred-amount {
            font-size: 2.5rem;
            font-weight: 800;
            color: #818cf8;
            margin: 0.35rem 0;
        }
        .pred-state {
            font-size: 0.75rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #64748b;
            font-weight: 600;
        }
        .metric-card {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 12px;
            padding: 0.7rem 0.4rem;
            text-align: center;
        }
        .metric-num {
            font-size: 1.15rem;
            font-weight: 800;
            color: #60a5fa;
        }
        .metric-lbl {
            font-size: 0.75rem;
            color: #94a3b8;
        }
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            font-weight: 700;
            width: 100%;
        }
        div[data-testid="stButton"] > button {
            background: rgba(30, 41, 59, 0.9);
            color: #e2e8f0;
            border: 1px solid rgba(148, 163, 184, 0.3);
            border-radius: 10px;
            padding: 0.65rem 1rem;
            font-weight: 600;
            width: 100%;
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
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def find_model_file() -> str | None:
    app_dir = Path(__file__).resolve().parent
    search_dirs = [Path.cwd(), app_dir]
    candidate_names = ("ANNN.pkl")

    for folder in search_dirs:
        for name in candidate_names:
            candidate = (folder / name).resolve()
            if candidate.is_file() and candidate.suffix.lower() == ".pkl":
                return str(candidate)

    for folder in search_dirs:
        if folder.is_dir():
            for pkl_path in sorted(folder.glob("*.pkl")):
                resolved = pkl_path.resolve()
                if resolved.is_file():
                    return str(resolved)

    return None


@st.cache_resource
def load_ann_model(model_path: str):
    target = Path(model_path).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Model path is not a valid file: {target}")
    _ = keras.config.backend()
    with open(target, "rb") as handle:
        return pickle.load(handle)


def apply_numeric_values(values):
    st.session_state.income = float(values[0])
    st.session_state.limit = float(values[1])
    st.session_state.rating = float(values[2])
    st.session_state.cards = float(values[3])
    st.session_state.age = float(values[4])
    st.session_state.education = float(values[5])

    st.session_state.gender = {v: k for k, v in GENDER_MAP.items()}.get(float(values[6]), "Female")
    st.session_state.student = {v: k for k, v in STUDENT_MAP.items()}.get(float(values[7]), "No")
    st.session_state.married = {v: k for k, v in MARRIED_MAP.items()}.get(float(values[8]), "Yes")
    st.session_state.ethnicity = {v: k for k, v in ETHNICITY_MAP.items()}.get(float(values[9]), "Caucasian")


def parse_csv_paste():
    raw_text = st.session_state.get("csv_input", "").strip()
    if not raw_text:
        return False
    items = [part.strip() for part in raw_text.split(",") if part.strip() != ""]
    if len(items) != 10:
        st.warning("Please enter 10 comma-separated numbers.")
        return False
    try:
        parsed = [float(item) for item in items]
    except ValueError:
        st.warning("All 10 comma-separated values must be numeric.")
        return False
    apply_numeric_values(parsed)
    return True


def reset_all_fields():
    for key, val in DEFAULTS.items
