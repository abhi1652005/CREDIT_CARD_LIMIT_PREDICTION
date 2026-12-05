from pathlib import Path
import pickle
import keras
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Balance Studio",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(160deg, #06131a 0%, #0b1f2a 48%, #071017 100%);
            color: #ecfeff;
        }
        .top-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: rgba(16, 185, 129, 0.07);
            border: 1px solid rgba(52, 211, 153, 0.25);
            border-radius: 18px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.4rem;
        }
        .brand-title {
            font-size: 2.05rem;
            font-weight: 800;
            color: #f0fdfa;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .brand-sub {
            color: #99f6e4;
            font-size: 0.95rem;
            margin: 0.3rem 0 0 0;
        }
        .badge-live {
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid #34d399;
            color: #6ee7b7;
            padding: 0.4rem 0.9rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            white-space: nowrap;
        }
        .panel-label {
            font-size: 1rem;
            font-weight: 700;
            color: #5eead4;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.85rem;
        }
        .balance-display {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(6, 182, 212, 0.14));
            border: 1px solid rgba(94, 234, 212, 0.45);
            border-radius: 18px;
            padding: 1.8rem 1.4rem;
            text-align: center;
            margin-bottom: 1.1rem;
        }
        .balance-eyebrow {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #99f6e4;
        }
        .balance-amount {
            font-size: 2.55rem;
            font-weight: 900;
            color: #ffffff;
            margin: 0.35rem 0;
        }
        .balance-status {
            font-size: 0.78rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #5eead4;
        }
        .kpi-tile {
            background: rgba(8, 25, 34, 0.85);
            border: 1px solid rgba(94, 234, 212, 0.2);
            border-radius: 12px;
            padding: 0.75rem 0.5rem;
            text-align: center;
        }
        .kpi-val {
            font-size: 1.15rem;
            font-weight: 800;
            color: #2dd4bf;
        }
        .kpi-lbl {
            font-size: 0.74rem;
            color: #94a3b8;
        }
        div[data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(90deg, #059669 0%, #0d9488 100%);
            color: #ffffff;
            font-weight: 700;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            width: 100%;
        }
        div[data-testid="stButton"] > button {
            background: rgba(15, 41, 54, 0.9);
            color: #ccfbf1;
            border: 1px solid rgba(94, 234, 212, 0.3);
            border-radius: 10px;
            padding: 0.6rem 1rem;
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
