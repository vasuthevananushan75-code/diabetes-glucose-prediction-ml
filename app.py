from pathlib import Path
from datetime import datetime, date, time
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "final_glucose_model.pkl"
FEATURE_PATH = ROOT / "models" / "final_feature_list.json"
METADATA_PATH = ROOT / "models" / "final_model_metadata.json"

DATA_PATH = ROOT / "data" / "processed" / "ml_features_cleaned.csv"

COMPARISON_PATH = ROOT / "outputs" / "cleaned_algorithm_comparison.csv"
IMPORTANCE_PATH = ROOT / "outputs" / "final_feature_importance.csv"

st.set_page_config(
    page_title="Glucose Prediction ML",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

[data-testid="stSidebar"] {
    background-color: #101a2b;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #142b4a;
}

.subtitle {
    color: #667085;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5eaf2;
    padding: 18px;
    border-radius: 12px;
}

div.stButton > button {
    border-radius: 9px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL AND FILES
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


# Verify required files
required_files = [
    MODEL_PATH,
    FEATURE_PATH,
    METADATA_PATH
]

missing_files = [
    str(p.name)
    for p in required_files
    if not p.exists()
]

if missing_files:
    st.error("Required model files are missing:")
    st.write(missing_files)
    st.stop()

model = load_model()
features = load_json(FEATURE_PATH)
metadata = load_json(METADATA_PATH)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown("# 🩺 GLUCOSE ML")
st.sidebar.caption("Machine Learning Research Project")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "Glucose Prediction",
        "Model Performance",
        "Feature Importance",
        "Dataset Analysis",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Model Information")
st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write(f"Features: {len(features)}")
st.sidebar.write("Status: Model Loaded")

st.sidebar.divider()

st.sidebar.caption(
    "Educational research project. "
    "Not intended for medical diagnosis."
)

# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.markdown(
        '<div class="main-title">Diabetes Glucose Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Machine Learning Based Glucose Prediction Research System</div>',
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Algorithm",
        "Random Forest"
    )

    c2.metric(
        "Input Features",
        len(features)
    )

    c3.metric(
        "Training Samples",
        f"{metadata.get('training_samples', 0):,}"
    )

    c4.metric(
        "Patients",
        metadata.get("training_patients", 0)
    )

    st.divider()

    st.subheader("Project Overview")

    st.write("""
    This project uses historical diabetes data to develop
    a machine learning model that estimates glucose values
    using previous glucose measurements and recorded
    insulin, meal, exercise and event information.
    """)

    left, right = st.columns(2)

    with left:

        st.markdown("### Project Objectives")

        st.markdown("""
        - Analyze historical glucose records.
        - Perform data cleaning and preprocessing.
        - Engineer time-based features.
        - Compare machine learning algorithms.
        - Train a Random Forest regression model.
        - Develop an interactive prediction dashboard.
        """)

    with right:

        st.markdown("### Technologies Used")

        st.markdown("""
        - Python
        - Pandas and NumPy
        - Scikit-learn
        - Matplotlib
        - Plotly
        - Streamlit
        - Joblib
        """)

    st.divider()

    st.info(
        "This is an experimental educational ML project. "
        "Its predictions are not clinically validated."
    )


# ==========================================
# GLUCOSE PREDICTION
# ==========================================

elif page == "Glucose Prediction":

    st.title("🩺 Glucose Prediction")

    st.write(
        "Enter historical readings and recorded event information."
    )

    st.warning(
        "Use this interface for software demonstration only. "
        "Do not use predictions for medical or insulin decisions."
    )

    with st.form("prediction_form"):

        st.subheader("1. Glucose History")

        c1, c2, c3 = st.columns(3)

        with c1:
            previous_1 = st.number_input(
                "Most Recent Glucose (mg/dL)",
                min_value=0.1,
                value=150.0
            )

        with c2:
            previous_2 = st.number_input(
                "Second Previous Reading",
                min_value=0.1,
                value=145.0
            )

        with c3:
            previous_3 = st.number_input(
                "Third Previous Reading",
                min_value=0.1,
                value=140.0
            )

        minutes = st.number_input(
            "Minutes Since Previous Reading",
            min_value=0.1,
            value=240.0
        )

        st.divider()

        st.subheader("2. Measurement Date and Time")

        c1, c2 = st.columns(2)

        with c1:
            measurement_date = st.date_input(
                "Measurement Date",
                value=date.today()
            )

        with c2:
            measurement_time = st.time_input(
                "Measurement Time",
                value=time(13, 30)
            )

        st.divider()

        st.subheader("3. Insulin Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            regular_insulin = st.number_input(
                "Regular Insulin (6h)",
                min_value=0.0,
                value=0.0
            )

        with c2:
            nph_insulin = st.number_input(
                "NPH Insulin (14h)",
                min_value=0.0,
                value=0.0
            )

        with c3:
            ultralente_insulin = st.number_input(
                "Ultralente Insulin (30h)",
                min_value=0.0,
                value=0.0
            )

        st.caption(
            "Use the original dataset's recorded units and definitions. "
            "These fields are not medication recommendations."
        )

        st.divider()

        st.subheader("4. Meal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            meal_typical = st.number_input(
                "Typical Meals",
                min_value=0,
                value=1,
                step=1
            )

        with c2:
            meal_more = st.number_input(
                "More-than-usual Meals",
                min_value=0,
                value=0,
                step=1
            )

        with c3:
            meal_less = st.number_input(
                "Less-than-usual Meals",
                min_value=0,
                value=0,
                step=1
            )

        st.divider()

        st.subheader("5. Exercise Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            exercise_typical = st.number_input(
                "Typical Exercise",
                min_value=0,
                value=0,
                step=1
            )

        with c2:
            exercise_more = st.number_input(
                "More Exercise",
                min_value=0,
                value=0,
                step=1
            )

        with c3:
            exercise_less = st.number_input(
                "Less Exercise",
                min_value=0,
                value=0,
                step=1
            )

        st.divider()

        st.subheader("6. Special Events")

        c1, c2 = st.columns(2)

        with c1:
            hypo_events = st.number_input(
                "Hypoglycemia Event Records",
                min_value=0,
                value=0,
                step=1
            )

        with c2:
            special_events = st.number_input(
                "Other Special Event Records",
                min_value=0,
                value=0,
                step=1
            )

        st.divider()

        st.subheader("7. Measurement Type")

        measurement_code = st.selectbox(
            "Select Measurement Code",
            [48, 57, 58, 59, 60, 61, 62, 63, 64]
        )

        submitted = st.form_submit_button(
            "Generate Glucose Prediction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        timestamp = datetime.combine(
            measurement_date,
            measurement_time
        )

        input_values = {

            "previous_glucose_1": previous_1,
            "previous_glucose_2": previous_2,
            "previous_glucose_3": previous_3,

            "minutes_since_previous_glucose": minutes,

            "hour": timestamp.hour,
            "day_of_week": timestamp.weekday(),
            "month": timestamp.month,

            "regular_insulin_6h": regular_insulin,
            "nph_insulin_14h": nph_insulin,
            "ultralente_insulin_30h": ultralente_insulin,

            "meal_typical_6h": meal_typical,
            "meal_more_6h": meal_more,
            "meal_less_6h": meal_less,

            "exercise_typical_6h": exercise_typical,
            "exercise_more_6h": exercise_more,
            "exercise_less_6h": exercise_less,

            "hypoglycemia_events_24h": hypo_events,
            "special_events_24h": special_events
        }

        for code in [
            48, 57, 58, 59, 60, 61, 62, 63, 64
        ]:

            input_values[
                f"measurement_code_{code}"
            ] = int(code == measurement_code)

        input_df = pd.DataFrame(
            [[input_values.get(f, np.nan) for f in features]],
            columns=features
        )

        if input_df.isna().any().any():

            st.error(
                "Feature mismatch. Please check model feature list."
            )

        else:

            try:

                prediction = float(
                    model.predict(input_df)[0]
                )

                if not np.isfinite(prediction):
                    raise ValueError("Invalid prediction.")

                st.session_state["last_prediction"] = prediction

                st.divider()

                st.subheader("Prediction Result")

                st.metric(
                    "Experimental Predicted Glucose",
                    f"{prediction:.2f} mg/dL"
                )

                st.success(
                    "Prediction generated successfully."
                )

                st.warning(
                    "This is an experimental model output, "
                    "not a medical measurement or diagnosis."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    performance = metadata.get(
        "nested_cv_estimated_performance", {}
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{performance.get('MAE', 0):.2f} mg/dL"
    )

    c2.metric(
        "RMSE",
        f"{performance.get('RMSE', 0):.2f} mg/dL"
    )

    c3.metric(
        "R² Score",
        f"{performance.get('R2', 0):.4f}"
    )

    st.caption(
        "Metrics are estimates from patient-wise nested cross-validation."
    )

    st.divider()

    st.subheader("Algorithm Comparison")

    if COMPARISON_PATH.exists():

        comparison = load_csv(str(COMPARISON_PATH))

        fig = px.bar(
            comparison,
            x="Model",
            y="MAE",
            title="Model Comparison - MAE",
            text_auto=".2f",
            color="Model"
        )

        fig.update_layout(
            showlegend=False,
            xaxis_title="Machine Learning Model",
            yaxis_title="MAE (mg/dL)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig2 = px.bar(
            comparison,
            x="Model",
            y="R2",
            title="Model Comparison - R²",
            color="Model"
        )

        fig2.update_layout(showlegend=False)

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Model comparison file is not available.")

    st.info(
        "The model has limited predictive performance. "
        "External clinical validation has not been performed."
    )


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

elif page == "Feature Importance":

    st.title("🎯 Feature Importance")

    st.write(
        "Relative feature importance from the final Random Forest model."
    )

    if IMPORTANCE_PATH.exists():

        importance = load_csv(str(IMPORTANCE_PATH))

    else:

        rf = model.named_steps["model"]

        importance = pd.DataFrame({
            "feature": features,
            "importance": rf.feature_importances_
        })

    importance = importance.sort_values(
        "importance", ascending=False
    )

    fig = px.bar(
        importance.head(15).sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title="Top 15 Important Features"
    )

    fig.update_layout(
        xaxis_title="Relative Importance",
        yaxis_title="Feature"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Complete Feature Importance")

    st.dataframe(
        importance,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Feature importance measures model reliance in its fitted trees; "
        "it does not establish causation."
    )


# ==========================================
# DATASET ANALYSIS
# ==========================================

elif page == "Dataset Analysis":

    st.title("📁 Dataset Analysis")

    if DATA_PATH.exists():

        data = load_csv(str(DATA_PATH))

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Total Samples",
            f"{len(data):,}"
        )

        c2.metric(
            "Patients",
            data["patient_id"].nunique()
        )

        c3.metric(
            "Features",
            len(features)
        )

        st.divider()

        st.subheader("Glucose Distribution")

        fig = px.histogram(
            data,
            x="target_glucose",
            nbins=50,
            title="Glucose Value Distribution",
            labels={
                "target_glucose": "Glucose (mg/dL)"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Glucose Statistics")

        st.dataframe(
            data["target_glucose"].describe().to_frame(),
            use_container_width=True
        )

    else:

        st.error("Cleaned dataset not found.")


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About This Project")

    st.subheader("Diabetes Glucose Prediction Using Machine Learning")

    st.write("""
    This project explores the use of historical diabetes
    records to estimate glucose values using supervised
    machine learning regression techniques.
    """)

    st.subheader("Dataset")

    st.write("""
    The project uses the historical UCI Diabetes dataset.
    It contains patient glucose measurements and related
    insulin, meal, exercise and event records.
    """)

    st.subheader("Machine Learning Methodology")

    st.markdown("""
    1. Data collection.
    2. Data cleaning.
    3. Exploratory data analysis.
    4. Feature engineering.
    5. Algorithm comparison.
    6. Patient-wise nested cross-validation.
    7. Hyperparameter optimization.
    8. Final model training.
    9. Prediction application development.
    """)

    st.subheader("Final Algorithm")

    st.write("Random Forest Regressor")

    st.subheader("Project Limitations")

    st.warning("""
    - Historical dataset with limited patient diversity.
    - Limited predictive performance.
    - External validation has not been performed.
    - Not clinically validated.
    - Not suitable for diagnosis or treatment decisions.
    """)

    st.subheader("Technologies")

    st.write(
        "Python | Pandas | NumPy | Scikit-learn | "
        "Plotly | Streamlit"
    )

    st.divider()

    st.caption(
        "Developed as an educational Machine Learning research project."
    )
