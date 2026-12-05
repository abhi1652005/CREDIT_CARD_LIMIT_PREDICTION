import pickle
import numpy as np
import pandas as pd
import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="ANN Prediction Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS Styling ---
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #f8fafc;
    }
    .main-header {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        backdrop-filter: blur(10px);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .result-card {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.15), rgba(99, 102, 241, 0.15));
        border: 1px solid #38bdf8;
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-top: 1rem;
        animation: fadeIn 0.5s ease-in-out;
    }
    .result-label {
        font-size: 0.95rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.5rem;
    }
    .result-value {
        font-size: 2.75rem;
        font-weight: 800;
        color: #38bdf8;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #0284c7, #4f46e5);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 1.5rem;
        font-size: 1.05rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Load Cached Model ---
@st.cache_resource
def load_ann_model(model_path: str = "ANNN.pkl"):
    with open(model_path, "rb") as file:
        return pickle.load(file)


# --- Feature Labels (Rename these to match your dataset columns) ---
FEATURE_NAMES = [
    "Feature 1",
    "Feature 2",
    "Feature 3",
    "Feature 4",
    "Feature 5",
    "Feature 6",
    "Feature 7",
    "Feature 8",
    "Feature 9",
    "Feature 10",
]

# --- Sidebar ---
with st.sidebar:
    st.header("Model Architecture")
    st.info(
        "**Framework:** Keras 3 Sequential\n\n"
        "**Input Shape:** 10 Features\n\n"
        "**Hidden Layers:** Dense(8, ReLU) → Dense(15, ReLU)\n\n"
        "**Output Layer:** Dense(1, Linear)"
    )
    st.markdown("---")
    st.caption(
        "Tip: If your model was trained on scaled inputs (e.g., StandardScaler or MinMaxScaler), "
        "enter scaled values or load your saved scaler in `app.py`."
    )

# --- Header ---
st.markdown(
    """
    <div class="main-header">
        <h1>Artificial Neural Network Predictor</h1>
        <p>Enter the 10 input features below to generate real-time continuous predictions from <code>ANNN.pkl</code>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Load Model Safely ---
try:
    model = load_ann_model("ANNN.pkl")
except Exception as e:
    st.error(f"Failed to load `ANNN.pkl`: {e}")
    st.stop()

# --- Main Tabs ---
tab_single, tab_batch = st.tabs(["Single Prediction", "Batch CSV Prediction"])

with tab_single:
    with st.form("prediction_form"):
        st.subheader("Input Parameters")
        col1, col2 = st.columns(2, gap="large")

        user_inputs = []
        for idx, name in enumerate(FEATURE_NAMES):
            target_col = col1 if idx < 5 else col2
            with target_col:
                val = st.number_input(
                    label=name,
                    value=0.0,
                    step=0.1,
                    format="%.4f",
                    key=f"feat_{idx}",
                )
                user_inputs.append(val)

        submitted = st.form_submit_button("Run Prediction")

    if submitted:
        input_array = np.array([user_inputs], dtype=np.float32)
        prediction = model.predict(input_array, verbose=0)
        predicted_value = float(prediction[0][0])

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Output</div>
                <div class="result-value">{predicted_value:,.4f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with tab_batch:
    st.subheader("Upload CSV for Batch Inference")
    st.write("Upload a CSV file containing **10 numeric columns** matching the model's feature order.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:", df.head())

        if df.shape[1] != 10:
            st.warning(f"Expected 10 feature columns, but found {df.shape[1]}.")
        else:
            if st.button("Predict Batch"):
                preds = model.predict(df.values.astype(np.float32), verbose=0)
                df["Predicted_Output"] = preds.flatten()
                st.success("Batch predictions complete!")
                st.dataframe(df, use_container_width=True)

                csv_out = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Predictions CSV",
                    data=csv_out,
                    file_name="ann_predictions.csv",
                    mime="text/csv",
                )
