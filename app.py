import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="ANN Column Predictor",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    .header-box {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 14px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.5rem;
    }
    .header-box h1 {
        margin: 0;
        color: #38bdf8;
        font-size: 1.9rem;
    }
    .header-box p {
        margin: 0.35rem 0 0 0;
        color: #cbd5e1;
    }
    .pred-box {
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid #38bdf8;
        border-radius: 14px;
        padding: 1.75rem;
        text-align: center;
        margin-top: 1.25rem;
    }
    .pred-title {
        color: #94a3b8;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .pred-num {
        color: #38bdf8;
        font-size: 2.5rem;
        font-weight: 800;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Define exact column names in order (10 input columns)
COLUMNS = [
    "Column_1",
    "Column_2",
    "Column_3",
    "Column_4",
    "Column_5",
    "Column_6",
    "Column_7",
    "Column_8",
    "Column_9",
    "Column_10",
]
TARGET_COLUMN = "Predicted_Value"


@st.cache_resource
def load_model(path: str = "ANNN.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


st.markdown(
    """
    <div class="header-box">
        <h1>ANN Column-Wise Prediction App</h1>
        <p>Provide values for all 10 input columns to predict <strong>Predicted_Value</strong>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model("ANNN.pkl")
except Exception as err:
    st.error(f"Error loading ANNN.pkl: {err}")
    st.stop()

tab1, tab2 = st.tabs(["By Column (Single Row)", "By Column (CSV File)"])

with tab1:
    with st.form("column_form"):
        left_cols, right_cols = st.columns(2, gap="large")
        column_values = {}

        for i, col_name in enumerate(COLUMNS):
            container = left_cols if i < 5 else right_cols
            with container:
                column_values[col_name] = st.number_input(
                    label=col_name,
                    value=0.0,
                    step=0.1,
                    format="%.4f",
                    key=f"input_{col_name}",
                )

        run_btn = st.form_submit_button("Predict Output", use_container_width=True)

    if run_btn:
        row_df = pd.DataFrame([[column_values[c] for c in COLUMNS]], columns=COLUMNS, dtype=np.float32)
        pred = float(model.predict(row_df.values, verbose=0)[0][0])

        st.markdown(
            f"""
            <div class="pred-box">
                <div class="pred-title">{TARGET_COLUMN}</div>
                <div class="pred-num">{pred:,.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(row_df.assign(**{TARGET_COLUMN: pred}), use_container_width=True)

with tab2:
    file = st.file_uploader("Upload CSV with the 10 feature columns", type=["csv"])
    if file is not None:
        df = pd.read_csv(file)
        missing_cols = [c for c in COLUMNS if c not in df.columns]

        if missing_cols:
            st.error(f"Missing required columns: {missing_cols}")
        else:
            ordered_df = df[COLUMNS].astype(np.float32)
            if st.button("Generate Column Predictions", use_container_width=True):
                preds = model.predict(ordered_df.values, verbose=0).flatten()
                result_df = df.copy()
                result_df[TARGET_COLUMN] = preds
                st.dataframe(result_df, use_container_width=True)
                st.download_button(
                    "Download CSV with Predictions",
                    data=result_df.to_csv(index=False).encode("utf-8"),
                    file_name="predictions_by_column.csv",
                    mime="text/csv",
                )
