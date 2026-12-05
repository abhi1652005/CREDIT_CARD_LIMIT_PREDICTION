import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Card Limit Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #0b1120 0%, #172554 100%);
            color: #f8fafc;
        }
        .hero-card {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 16px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.5rem;
        }
        .hero-card h1 {
            margin: 0;
            font-size: 1.9rem;
            color: #7dd3fc;
        }
        .hero-card p {
            margin: 0.4rem 0 0 0;
            color: #cbd5e1;
        }
        .output-card {
            background: rgba(14, 165, 233, 0.14);
            border: 1px solid #38bdf8;
            border-radius: 16px;
            padding: 1.75rem;
            text-align: center;
            margin-top: 1.25rem;
        }
        .output-label {
            font-size: 0.85rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #bae6fd;
        }
        .output-value {
            font-size: 2.6rem;
            font-weight: 800;
            color: #ffffff;
            margin-top: 0.3rem;
        }
        div.stButton > button, div.stFormSubmitButton > button {
            background: linear-gradient(90deg, #0284c7 0%, #2563eb 100%);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            padding: 0.65rem 1.25rem;
            font-weight: 600;
            width: 100%;
        }
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {
            opacity: 0.92;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = "ANNN.pkl"  # Change to "ANNN_2.pkl" if your repo file has that name

FEATURE_COLUMNS = [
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
TARGET_COLUMN = "Predicted_Credit_Limit"


@st.cache_resource
def load_model(model_path: str):
    with open(model_path, "rb") as f:
        return pickle.load(f)


with st.sidebar:
    st.header("Model Details")
    st.markdown(
        f"""
        - **Model File:** `{MODEL_PATH}`
        - **Architecture:** Keras `Sequential`
        - **Inputs:** 10 numeric features
        - **Hidden Layers:** Dense(8, ReLU) → Dense(15, ReLU)
        - **Output:** Dense(1, Linear)
        - **Loss:** `mse`
        """
    )
    st.caption("Update `FEATURE_COLUMNS` in `app.py` to match your exact dataset columns.")

st.markdown(
    """
    <div class="hero-card">
        <h1>Credit Card Limit Prediction</h1>
        <p>Enter all 10 input features or upload a CSV file to estimate credit card limits.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load `{MODEL_PATH}`: {exc}")
    st.stop()

single_tab, batch_tab = st.tabs(["Single Applicant", "Batch CSV"])

with single_tab:
    with st.form("single_prediction_form"):
        col_left, col_right = st.columns(2, gap="large")
        inputs = []

        for idx, col_name in enumerate(FEATURE_COLUMNS):
            target_container = col_left if idx < 5 else col_right
            with target_container:
                val = st.number_input(
                    label=col_name,
                    value=0.0,
                    step=0.1,
                    format="%.4f",
                    key=f"input_{idx}",
                )
                inputs.append(val)

        submitted = st.form_submit_button("Predict Credit Limit")

    if submitted:
        x_input = np.array([inputs], dtype=np.float32)
        pred = float(model.predict(x_input, verbose=0)[0][0])

        st.markdown(
            f"""
            <div class="output-card">
                <div class="output-label">{TARGET_COLUMN}</div>
                <div class="output-value">{pred:,.2f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        summary_df = pd.DataFrame([inputs + [pred]], columns=FEATURE_COLUMNS + [TARGET_COLUMN])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

with batch_tab:
    uploaded_csv = st.file_uploader("Upload a CSV with 10 numeric feature columns", type=["csv"])
    if uploaded_csv is not None:
        df = pd.read_csv(uploaded_csv)
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)

        if df.shape[1] != 10:
            st.warning(f"Expected 10 feature columns, got {df.shape[1]}.")
        else:
            if st.button("Run Batch Prediction"):
                x_batch = df.iloc[:, :10].to_numpy(dtype=np.float32)
                preds = model.predict(x_batch, verbose=0).reshape(-1)

                result_df = df.copy()
                result_df[TARGET_COLUMN] = preds
                st.success("Batch predictions generated.")
                st.dataframe(result_df, use_container_width=True, hide_index=True)

                st.download_button(
                    label="Download Predictions CSV",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="annn_predictions.csv",
                    mime="text/csv",
                )
