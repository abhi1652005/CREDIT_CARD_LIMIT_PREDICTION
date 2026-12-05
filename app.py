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

st.title("💳 Credit Balance Predictor")
st.caption("Enter customer details to estimate credit card balance using ANNN.pkl.")

model_path = get_annn_path()
model = None
load_err = None

if model_path is not None:
    with st.spinner("Loading ANNN.pkl..."):
        try:
            model = load_annn_model(str(model_path))
            st.success("Model online: ANNN.pkl")
        except Exception as exc:
            load_err = str(exc)
else:
    st.warning("ANNN.pkl was not found in the app directory.")

if load_err:
    st.error(f"Error loading ANNN.pkl: {load_err}")
if warn_msg:
    st.warning(warn_msg)
if status_msg:
    st.info(status_msg)

st.divider()

left_col, right_col = st.columns([1.35, 1.0], gap="large")

with left_col:
    with st.container(border=True):
        st.subheader("Input Features")
        with st.form("credit_form"):
            c1, c2 = st.columns(2)
            c1.number_input("Income (in $1000s)", key="income", step=1.0)
            c2.number_input("Limit (credit limit)", key="limit", step=50.0)

            c3, c4 = st.columns(2)
            c3.number_input("Rating (credit rating)", key="rating", step=5.0)
            c4.number_input("Cards (number of cards)", key="cards", step=1.0)

            c5, c6 = st.columns(2)
            c5.number_input("Age (years)", key="age", step=1.0)
            c6.number_input("Education (years of education)", key="education", step=1.0)

            c7, c8 = st.columns(2)
            c7.selectbox("Gender", list(GENDER_MAP.keys()), key="gender")
            c8.selectbox("Student", list(STUDENT_MAP.keys()), key="student")

            c9, c10 = st.columns(2)
            c9.selectbox("Married", list(MARRIED_MAP.keys()), key="married")
            c10.selectbox("Ethnicity", list(ETHNICITY_MAP.keys()), key="ethnicity")

            st.text_input(
                "Or paste all values (select fields use numeric codes), comma separated:",
                placeholder="e.g. 45, 4700, 350, 3, 55, 13, 1, 0, 1, 2",
                key="csv_input",
            )

            b_left, b_right = st.columns([2, 1])
            go_pred = b_left.form_submit_button("Predict", type="primary", use_container_width=True)
            go_csv = b_right.form_submit_button("Apply CSV", use_container_width=True)

        st.button("Reset", on_click=reset_fields, use_container_width=True)

    if go_csv:
        st.session_state["_trigger_csv_apply"] = True
        st.rerun()

    if go_pred:
        csv_raw = st.session_state.get("csv_input", "").strip()
        if csv_raw:
            parsed_csv = parse_ten_floats(csv_raw)
            if isinstance(parsed_csv, str):
                st.warning(parsed_csv)
                row_vals = [
                    float(st.session_state.income),
                    float(st.session_state.limit),
                    float(st.session_state.rating),
                    float(st.session_state.cards),
                    float(st.session_state.age),
                    float(st.session_state.education),
                    float(GENDER_MAP[st.session_state.gender]),
                    float(STUDENT_MAP[st.session_state.student]),
                    float(MARRIED_MAP[st.session_state.married]),
                    float(ETHNICITY_MAP[st.session_state.ethnicity]),
                ]
            else:
                row_vals = [float(x) for x in parsed_csv]
        else:
            row_vals = [
                float(st.session_state.income),
                float(st.session_state.limit),
                float(st.session_state.rating),
                float(st.session_state.cards),
                float(st.session_state.age),
                float(st.session_state.education),
                float(GENDER_MAP[st.session_state.gender]),
                float(STUDENT_MAP[st.session_state.student]),
                float(MARRIED_MAP[st.session_state.married]),
                float(ETHNICITY_MAP[st.session_state.ethnicity]),
            ]

        vec = np.array([row_vals], dtype=np.float32)

        if model is not None:
            with st.spinner("Running prediction..."):
                out = model.predict(vec, verbose=0)
            st.session_state.prediction = float(np.asarray(out).reshape(-1)[0])
            st.session_state.last_inputs = row_vals
            st.rerun()
        else:
            st.error("ANNN.pkl is not loaded.")

with right_col:
    with st.container(border=True):
        st.subheader("Prediction")
        p_val = st.session_state.prediction

        if p_val is None:
            st.metric(label="PREDICTED BALANCE", value="—", delta="Awaiting input")
        else:
            st.metric(label="PREDICTED BALANCE", value=f"${p_val:,.2f}", delta="Prediction ready")

        st.divider()

        m1, m2, m3 = st.columns(3)
        m1.metric("Inputs", "10")
        m2.metric("Layers", "4")
        m3.metric("Units", "34")

    if p_val is not None and st.session_state.last_inputs is not None:
        with st.container(border=True):
            st.caption("Summary")
            df_res = pd.DataFrame(
                [st.session_state.last_inputs + [round(p_val, 2)]],
                columns=[
                    "Income",
                    "Limit",
                    "Rating",
                    "Cards",
                    "Age",
                    "Education",
                    "Gender",
                    "Student",
                    "Married",
                    "Ethnicity",
                    "Predicted_Balance",
                ],
            )
            st.dataframe(df_res, use_container_width=True, hide_index=True)
