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
        .status-pill-wrap {
            display: flex;
            justify-content: center;
            margin-bottom: 0.4rem;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.4);
            color: #6ee7b7;
            padding: 4px 14px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
        }
        .hero-title {
            text-align: center;
            font-size: 2.4rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0.2rem 0 0.4rem 0;
        }
        .hero-sub {
            text-align: center;
            color: #94a3b8;
            font-size: 1rem;
            margin-bottom: 1.8rem;
        }
        .section-heading {
            font-size: 1.15rem;
            font-weight: 700;
            color: #f8fafc;
            border-left: 4px solid #6366f1;
            padding-left: 10px;
            margin-bottom: 1rem;
        }
        .pred-panel {
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.95));
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 16px;
            padding: 1.6rem;
            text-align: center;
            margin-bottom: 1.2rem;
        }
        .pred-caption {
            font-size: 0.78rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #94a3b8;
            font-weight: 600;
        }
        .pred-main {
            font-size: 2.35rem;
            font-weight: 800;
            color: #818cf8;
            margin: 0.35rem 0;
        }
        .pred-sub {
            font-size: 0.78rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #64748b;
        }
        .stat-box {
            background: rgba(15, 23, 42, 0.8);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 0.75rem 0.5rem;
            text-align: center;
        }
        .stat-num {
            font-size: 1.15rem;
            font-weight: 800;
            color: #60a5fa;
        }
        .stat-lbl {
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
    "quick_csv": "",
    "predicted_value": None,
}

for key, default_val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default_val


def resolve_model_file():
    for fname in ("ANNN.pkl"):
        p = Path(fname)
        if p.exists():
            return p
    return None


@st.cache_resource
def load_ann_model(model_file: str):
    _ = keras.config.backend()
    with open(model_file, "rb") as f:
        return pickle.load(f)


def apply_csv_string():
    raw = st.session_state.get("quick_csv", "").strip()
    if not raw:
        return
    parts = [x.strip() for x in raw.split(",") if x.strip() != ""]
    if len(parts) != 10:
        st.warning("Please enter exactly 10 comma-separated numbers.")
        return
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        st.warning("Could not parse all 10 values as numbers.")
        return

    st.session_state.income = nums[0]
    st.session_state.limit = nums[1]
    st.session_state.rating = nums[2]
    st.session_state.cards = nums[3]
    st.session_state.age = nums[4]
    st.session_state.education = nums[5]

    inv_gender = {v: k for k, v in GENDER_MAP.items()}
    inv_student = {v: k for k, v in STUDENT_MAP.items()}
    inv_married = {v: k for k, v in MARRIED_MAP.items()}
    inv_ethnicity = {v: k for k, v in ETHNICITY_MAP.items()}

    st.session_state.gender = inv_gender.get(nums[6], "Female")
    st.session_state.student = inv_student.get(nums[7], "No")
    st.session_state.married = inv_married.get(nums[8], "Yes")
    st.session_state.ethnicity = inv_ethnicity.get(nums[9], "Caucasian")


def reset_inputs():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def build_nn_svg() -> str:
    layer_sizes = [10, 8, 15, 1]
    x_positions = [55, 155, 255, 355]
    height = 250
    lines = []
    nodes = []

    coords_per_layer = []
    for l_idx, count in enumerate(layer_sizes):
        if count == 1:
            ys = [height / 2]
        else:
            margin = 22
            step = (height - 2 * margin) / (count - 1)
            ys = [margin + i * step for i in range(count)]
        coords_per_layer.append([(x_positions[l_idx], y) for y in ys])

    for l_idx in range(len(coords_per_layer) - 1):
        for x1, y1 in coords_per_layer[l_idx]:
            for x2, y2 in coords_per_layer[l_idx + 1]:
                lines.append(
                    f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                    f'stroke="rgba(129, 140, 248, 0.22)" stroke-width="1" />'
                )

    for pts in coords_per_layer:
        for cx, cy in pts:
            nodes.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" '
                f'fill="#1e1b4b" stroke="#818cf8" stroke-width="1.8" />'
            )

    return (
        '<svg viewBox="0 0 410 ' + str(height) + '" width="100%" height="230" '
        'xmlns="http://www.w3.org/2000/svg">'
        + "".join(lines)
        + "".join(nodes)
        + "</svg>"
    )


model_path = resolve_model_file()
model = None
load_error = None

if model_path is not None:
    try:
        model = load_ann_model(str(model_path))
    except Exception as exc:
        load_error = str(exc)

status_text = "Model online - Neural Network" if model is not None else "Model offline"
st.markdown(
    '<div class="status-pill-wrap"><div class="status-pill">'
    '<span class="status-dot"></span>' + status_text + "</div></div>",
    unsafe_allow_html=True,
)
st.markdown('<div class="hero-title">Credit Balance Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Enter the customer details and the trained neural network will estimate '
    "their credit card balance instantly.</div>",
    unsafe_allow_html=True,
)

if load_error:
    st.error("Failed to load pickle model: " + load_error)

left_panel, right_panel = st.columns([1.35, 1.0], gap="large")

with left_panel:
    st.markdown('<div class="section-heading">Input Features</div>', unsafe_allow_html=True)

    with st.form("credit_balance_form"):
        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            income = st.number_input("Income (in $1000s)", key="income", step=1.0)
        with r1_c2:
            limit = st.number_input("Limit (credit limit)", key="limit", step=50.0)

        r2_c1, r2_c2 = st.columns(2)
        with r2_c1:
            rating = st.number_input("Rating (credit rating)", key="rating", step=5.0)
        with r2_c2:
            cards = st.number_input("Cards (number of cards)", key="cards", step=1.0)

        r3_c1, r3_c2 = st.columns(2)
        with r3_c1:
            age = st.number_input("Age (years)", key="age", step=1.0)
        with r3_c2:
            education = st.number_input("Education (years of education)", key="education", step=1.0)

        r4_c1, r4_c2 = st.columns(2)
        with r4_c1:
            gender = st.selectbox("Gender", list(GENDER_MAP.keys()), key="gender")
        with r4_c2:
            student = st.selectbox("Student", list(STUDENT_MAP.keys()), key="student")

        r5_c1, r5_c2 = st.columns(2)
        with r5_c1:
            married = st.selectbox("Married", list(MARRIED_MAP.keys()), key="married")
        with r5_c2:
            ethnicity = st.selectbox("Ethnicity", list(ETHNICITY_MAP.keys()), key="ethnicity")

        st.text_input(
            "Or paste all values (select fields use numeric codes), comma separated:",
            placeholder="e.g. 45, 4700, 350, 3, 55, 13, 1, 0, 1, 2",
            key="quick_csv",
        )

        btn_c1, btn_c2 = st.columns([2.2, 1.0])
        with btn_c1:
            predict_submit = st.form_submit_button("Predict")
        with btn_c2:
            apply_csv_submit = st.form_submit_button("Apply CSV")

    st.button("Reset", on_click=reset_inputs)

    if apply_csv_submit:
        apply_csv_string()
        st.rerun()

    if predict_submit:
        if st.session_state.get("quick_csv", "").strip():
            apply_csv_string()

        feature_vector = np.array(
            [
                [
                    st.session_state.income,
                    st.session_state.limit,
                    st.session_state.rating,
                    st.session_state.cards,
                    st.session_state.age,
                    st.session_state.education,
                    GENDER_MAP[st.session_state.gender],
                    STUDENT_MAP[st.session_state.student],
                    MARRIED_MAP[st.session_state.married],
                    ETHNICITY_MAP[st.session_state.ethnicity],
                ]
            ],
            dtype=np.float32,
        )

        if model is not None:
            raw_out = model.predict(feature_vector, verbose=0)
            st.session_state.predicted_value = float(np.asarray(raw_out).reshape(-1)[0])
        else:
            st.error("Model file (`ANNN.pkl` or `ANNN_2.pkl`) not found in repository.")

with right_panel:
    st.markdown('<div class="section-heading">Prediction</div>', unsafe_allow_html=True)

    pred_val = st.session_state.predicted_value
    if pred_val is None:
        display_num = "—"
        display_state = "AWAITING INPUT"
    else:
        display_num = f"${pred_val:,.2f}"
        display_state = "PREDICTION READY"

    pred_html = (
        '<div class="pred-panel">'
        '<div class="pred-caption">PREDICTED BALANCE</div>'
        '<div class="pred-main">' + display_num + "</div>"
        '<div class="pred-sub">' + display_state + "</div>"
        "</div>"
    )
    st.markdown(pred_html, unsafe_allow_html=True)

    st.markdown(build_nn_svg(), unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            '<div class="stat-box"><div class="stat-num">10</div><div class="stat-lbl">Inputs</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            '<div class="stat-box"><div class="stat-num">4</div><div class="stat-lbl">Layers</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            '<div class="stat-box"><div class="stat-num">34</div><div class="stat-lbl">Total Units</div></div>',
            unsafe_allow_html=True,
        )

    if pred_val is not None:
        encoded_row = pd.DataFrame(
            [
                [
                    st.session_state.income,
                    st.session_state.limit,
                    st.session_state.rating,
                    st.session_state.cards,
                    st.session_state.age,
                    st.session_state.education,
                    GENDER_MAP[st.session_state.gender],
                    STUDENT_MAP[st.session_state.student],
                    MARRIED_MAP[st.session_state.married],
                    ETHNICITY_MAP[st.session_state.ethnicity],
                    pred_val,
                ]
            ],
            columns=[
                "Income",
                "Limit",
                "Rating",
                "Cards",
                "Age",
                "Education",
                "Gender_Code",
                "Student_Code",
                "Married_Code",
                "Ethnicity_Code",
                "Predicted_Balance",
            ],
        )
        st.dataframe(encoded_row, use_container_width=True, hide_index=True)
