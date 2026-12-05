from pathlib import Path
import pickle
import keras
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Card Limit Prediction",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #090d16 0%, #1e1b4b 55%, #0f172a 100%);
            color: #f8fafc;
        }
        .app-banner {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(165, 180, 252, 0.25);
            border-radius: 16px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.5rem;
        }
        .app-banner h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
            color: #93c5fd;
        }
        .app-banner p {
            margin: 0.4rem 0 0 0;
            color: #cbd5e1;
            font-size: 1rem;
        }
        .limit-card {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(139, 92, 246, 0.2));
            border: 1px solid #60a5fa;
            border-radius: 16px;
            padding: 2rem;
            text-align: center;
            margin-top: 1.25rem;
            animation: fadeUp 0.35s ease-out;
        }
        .limit-label {
            font-size: 0.85rem;
            font-weight: 600;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #bfdbfe;
        }
        .limit-value {
            font-size: 2.75rem;
            font-weight: 800;
            color: #ffffff;
            margin-top: 0.35rem;
        }
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        div.stButton > button, div.stFormSubmitButton > button {
            width: 100%;
            background: linear-gradient(90deg, #2563eb 0%, #7c3aed 100%);
            color: #ffffff;
            font-weight: 600;
            border: none;
            border-radius: 10px;
            padding: 0.7rem 1.25rem;
        }
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {
            filter: brightness(1.08);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Replace these 10 labels with your exact dataset column names in order
INPUT_COLUMNS = [
    "Feature_1",
    "Feature_2",
    "Feature_3",
    "Feature_4",
    "Feature_5",
    "Feature_6",
    "Feature_7",
    "Feature_8",
    "Feature_9",
    "Feature_10",
]
OUTPUT_COLUMN = "Predicted_Credit_Limit"


def resolve_model_file() -> Path | None:
    for candidate in ("ANNN.pkl", "ANNN_2.pkl"):
        path = Path(candidate)
        if path.exists():
            return path
    return None


@st.cache_resource
def load_credit_model(file_path_str: str):
    # Ensure Keras 3 is initialized before unpickling Sequential model
    _ = keras.config.backend()
    with open(file_path_str, "rb") as pickle_file:
        return pickle.load(pickle_file)


model_path = resolve_model_file()

with st.sidebar:
    st.header("Model & Deployment Info")
    st.markdown(
        f"""
        - **Detected Pickle:** `{model_path.name if model_path else "Not Found"}`
        - **Keras Version:** `3.13.2`
        - **Input Shape:** `10` numeric features
        - **Hidden Layers:** `Dense(8, relu)` → `Dense(15, relu)`
        - **Output Layer:** `Dense(1, linear)`
        - **Loss Function:** `mse`
        """
    )
    st.markdown("---")
    currency_prefix = st.text_input("Display Prefix (optional)", value="")
    st.caption("Edit `INPUT_COLUMNS` in `app.py` to match your training feature names.")

st.markdown(
    """
    <div class="app-banner">
        <h1>💳 Credit Card Limit Prediction Application</h1>
        <p>Enter applicant feature values or upload a CSV dataset to predict credit card limits using your ANN model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if model_path is None:
    st.error("Neither `ANNN.pkl` nor `ANNN_2.pkl` was found in the app directory. Place your `.pkl` file next to `app.py`.")
    st.stop()

try:
    model = load_credit_model(str(model_path))
except Exception as exc:
    st.error(f"Failed to read `{model_path.name}`: {exc}")
    st.stop()

tab_single, tab_batch = st.tabs(["Single Applicant Prediction", "Batch CSV Prediction"])

with tab_single:
    with st.form("credit_limit_form"):
        st.subheader("Applicant Input Features")
        left_col, right_col = st.columns(2, gap="large")
        values = []

        for idx, col_name in enumerate(INPUT_COLUMNS):
            target_col = left_col if idx < 5 else right_col
            with target_col:
                val = st.number_input(
                    label=col_name,
                    value=0.0,
                    step=0.1,
                    format="%.4f",
                    key=f"col_input_{idx}",
                )
                values.append(val)

        predict_clicked = st.form_submit_button("Predict Credit Limit")

    if predict_clicked:
        x_data = np.array([values], dtype=np.float32)
        raw_pred = model.predict(x_data, verbose=0)
        predicted_limit = float(np.asarray(raw_pred).reshape(-1)[0])

        formatted_limit = f"{currency_prefix}{predicted_limit:,.2f}"
        st.markdown(
            f"""
            <div class="limit-
