
import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

# -----------------------------
# 1. Page configuration
# -----------------------------

st.set_page_config(
    page_title="Appointment No-Show Predictor",
    layout="centered"
)

# -----------------------------
# 2. Load the trained model
# -----------------------------

@st.cache_resource
def load_model():
    model_path = Path(__file__).resolve().parent / "best_model.joblib"
    return joblib.load(model_path)


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model not found. Please run Step 14 first.")
    st.stop()

# -----------------------------
# 3. Application title
# -----------------------------

st.title("📅 Appointment No-Show Predictor")

st.write(
    "Enter the appointment and citizen information "
    "to estimate the probability of missing the appointment."
)

st.caption(
    "Educational project using fictional data. "
    "Predictions should not be used to make real administrative decisions."
)

st.divider()

# -----------------------------
# 4. User input
# -----------------------------

st.subheader("Appointment Information")

service = st.selectbox(
    "Service type",
    ["passport", "id_card", "civil_registry",
     "driving_license", "tax_office"]
)

day = st.selectbox(
    "Day of the week",
    ["Mon", "Tue", "Wed", "Thu", "Fri"]
)

hour = st.slider(
    "Appointment hour",
    min_value=8,
    max_value=16,
    value=10
)

lead = st.slider(
    "Days between booking and appointment",
    min_value=0,
    max_value=90,
    value=14
)

reminder = st.checkbox("Reminder already sent")

st.subheader("Citizen Information")

age = st.slider(
    "Age",
    min_value=18,
    max_value=90,
    value=40
)

distance = st.number_input(
    "Distance to the office (km)",
    min_value=0.5,
    max_value=80.0,
    value=8.0
)

job = st.selectbox(
    "Employment status",
    ["employed", "unemployed", "student", "retired"]
)

past = st.slider(
    "Number of previous missed appointments",
    min_value=0,
    max_value=4,
    value=0
)

email = st.checkbox("Has an email address")

# -----------------------------
# 5. Prepare input for the model
# -----------------------------

input_data = pd.DataFrame([{
    "age": age,
    "distance_km": distance,
    "service_type": service,
    "day_of_week": day,
    "hour": hour,
    "lead_time_days": lead,
    "reminder_sent": int(reminder),
    "past_no_shows": past,
    "employment_status": job,
    "has_email": int(email)
}])

# -----------------------------
# 6. Make prediction
# -----------------------------

st.divider()
st.subheader("Prediction Result")

if st.button("Predict No-Show Probability", type="primary"):

    probability = model.predict_proba(input_data)[0, 1]

    st.metric(
        label="Probability of missing the appointment",
        value=f"{probability:.1%}"
    )

    st.progress(float(probability))

    # Risk classification

    if probability >= 0.35:
        st.error("HIGH RISK")

        st.write(
            "A reminder and additional follow-up are recommended."
        )

    elif probability >= 0.20:
        st.warning("MEDIUM RISK")

        st.write(
            "Sending an additional reminder is recommended."
        )

    else:
        st.success("LOW RISK")

        st.write(
            "The predicted probability of absence is relatively low."
        )
