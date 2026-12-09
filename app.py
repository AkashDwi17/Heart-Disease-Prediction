
import streamlit as st
import joblib
import numpy as np

from pathlib import Path
from preprocessing import preprocess_input


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# ==========================================
# LOAD TRAINED MODEL AND SCALER
# ==========================================

@st.cache_resource
def load_artifacts():

    model = joblib.load(
        MODEL_DIR / "KNN_heart.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    columns = list(joblib.load(
        MODEL_DIR / "columns.pkl"
    ))

    # Validate artifact compatibility
    if model.n_features_in_ != len(columns):
        raise ValueError(
            "Model feature count does not match columns."
        )

    if scaler.n_features_in_ != len(columns):
        raise ValueError(
            "Scaler feature count does not match columns."
        )

    if hasattr(scaler, "feature_names_in_"):
        if list(scaler.feature_names_in_) != columns:
            raise ValueError(
                "Scaler feature order does not match columns."
            )

    return model, scaler, columns


try:
    model, scaler, columns = load_artifacts()

except Exception as error:
    st.error("Unable to load the trained model files.")
    st.exception(error)
    st.stop()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("❤️ Heart Health AI")

    st.markdown("### About the Project")

    st.write(
        """
        A machine learning application that uses
        K-Nearest Neighbors (KNN) to classify
        heart disease from patient information.
        """
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** KNN")
    st.write(f"**Neighbors:** {model.n_neighbors}")
    st.write("**Scaler:** StandardScaler")
    st.write(f"**Features:** {len(columns)}")
    st.write("**Framework:** Streamlit")

    st.divider()

    st.caption("Developed using Python and Machine Learning")


# ==========================================
# MAIN APPLICATION HEADER
# ==========================================

st.title("❤️ Heart Disease Prediction System")

st.markdown(
    """
    Enter the patient information below to generate
    a prediction using the trained machine learning model.
    """
)

st.info(
    "This application is an educational ML project, "
    "not a clinically validated diagnostic tool."
)

st.divider()


# ==========================================
# PATIENT INPUT FORM
# ==========================================

with st.form("patient_form"):

    st.subheader("Patient Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age (years)",
            min_value=18,
            max_value=120,
            value=45,
            step=1
        )

        sex = st.selectbox(
            "Sex",
            options=["M", "F"],
            format_func=lambda x: {
                "M": "Male",
                "F": "Female"
            }[x]
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            options=["TA", "ATA", "NAP", "ASY"],
            format_func=lambda x: {
                "TA": "Typical Angina",
                "ATA": "Atypical Angina",
                "NAP": "Non-Anginal Pain",
                "ASY": "Asymptomatic"
            }[x]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mmHg)",
            min_value=1,
            max_value=300,
            value=120,
            step=1
        )

    with col2:

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=1,
            max_value=1000,
            value=200,
            step=1
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar",
            options=[0, 1],
            format_func=lambda x: {
                0: "120 mg/dL or below",
                1: "Above 120 mg/dL"
            }[x]
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            options=["Normal", "ST", "LVH"],
            format_func=lambda x: {
                "Normal": "Normal",
                "ST": "ST-T Wave Abnormality",
                "LVH": "Left Ventricular Hypertrophy"
            }[x]
        )

        max_hr = st.number_input(
            "Maximum Heart Rate (bpm)",
            min_value=1,
            max_value=250,
            value=150,
            step=1
        )

    with col3:

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            options=["N", "Y"],
            format_func=lambda x: {
                "N": "No",
                "Y": "Yes"
            }[x]
        )

        oldpeak = st.number_input(
            "Oldpeak (ST Depression)",
            min_value=-5.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

        st_slope = st.selectbox(
            "ST Slope",
            options=["Up", "Flat", "Down"],
            format_func=lambda x: {
                "Up": "Upsloping",
                "Flat": "Flat",
                "Down": "Downsloping"
            }[x]
        )

    st.markdown("---")

    submitted = st.form_submit_button(
        "Generate Prediction",
        type="primary",
        use_container_width=True
    )


# ==========================================
# PREDICTION LOGIC
# ==========================================

if submitted:

    patient_data = {
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope
    }

    try:

        with st.spinner("Generating prediction..."):

            # Preprocess and scale patient data
            processed_data = preprocess_input(
                patient_data,
                columns,
                scaler
            )

            # Generate prediction
            prediction = model.predict(
                processed_data
            )[0]

            # Generate class probabilities
            probabilities = model.predict_proba(
                processed_data
            )[0]

            confidence = float(np.max(probabilities))

        st.divider()

        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            if prediction == 1:
                st.warning(
                    "Model prediction: Heart Disease"
                )

            elif prediction == 0:
                st.success(
                    "Model prediction: No Heart Disease"
                )

            else:
                st.write(f"Predicted class: {prediction}")

        with result_col2:

            st.metric(
                "Predicted Class Vote Share",
                f"{confidence * 100:.1f}%"
            )

            st.progress(confidence)

        st.subheader("Model Class Distribution")

        for label, probability in zip(
            model.classes_,
            probabilities
        ):

            st.write(
                f"Class {label}: "
                f"{probability * 100:.1f}%"
            )

            st.progress(float(probability))

        with st.expander("View Patient Input Data"):
            st.json(patient_data)

        st.caption(
            "KNN vote shares are not clinically calibrated "
            "heart disease risk probabilities."
        )

        st.warning(
            "Do not use this prediction to make medical "
            "decisions. Consult a qualified healthcare "
            "professional for medical evaluation."
        )

    except Exception as error:

        st.error("An error occurred during prediction.")
        st.exception(error)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align: center; color: gray;">
        Heart Disease Prediction System |
        Python · Scikit-learn · Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
