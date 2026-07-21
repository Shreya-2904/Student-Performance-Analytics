import streamlit as st
import joblib
import pandas as pd

# -------------------------
# Load trained model
# -------------------------
model = joblib.load("models/student_score_predictor.pkl")

coefficients = model.coef_

features = [
    "Hours Studied",
    "Attendance",
    "Previous Scores",
    "Tutoring Sessions"
]
# -------------------------
# Page Configuration
# -------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)
st.sidebar.title("📚 About")

st.sidebar.info("""
This application predicts a student's exam score using Machine Learning.

Model Used:
- Linear Regression

Dataset:
- Student Performance Factors

Built with:
- Python
- Pandas
- Scikit-learn
- Streamlit
""")

st.title("🎓 Student Performance Predictor")

st.write(
    """
Predict a student's exam score using a Machine Learning model
trained on student performance data.
"""
)

st.divider()

# -------------------------
# User Inputs
# -------------------------

hours = st.slider(
    "Hours Studied",
    min_value=1,
    max_value=45,
    value=20
)

attendance = st.slider(
    "Attendance (%)",
    min_value=60,
    max_value=100,
    value=80
)

previous_score = st.slider(
    "Previous Scores",
    min_value=50,
    max_value=100,
    value=70
)

tutoring = st.slider(
    "Tutoring Sessions",
    min_value=0,
    max_value=8,
    value=2
)

# -------------------------
# Prediction
# -------------------------

if st.button("Predict Exam Score"):

    input_data = pd.DataFrame({
        "Hours_Studied": [hours],
        "Attendance": [attendance],
        "Previous_Scores": [previous_score],
        "Tutoring_Sessions": [tutoring]
    })

    prediction = model.predict(input_data)[0]

    st.success(f"🎯 Predicted Exam Score: {prediction:.2f}")
    st.info(
    "Prediction is based on a Linear Regression model trained on over 6,600 student records."
)

st.divider()

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", "1.02")
col2.metric("RMSE", "2.10")
col3.metric("R² Score", "0.689")
st.write("""
- **Model:** Linear Regression
- **Dataset:** Student Performance Factors
- **Target Variable:** Exam Score
""")

st.divider()

st.subheader("📈 Feature Importance")

importance = pd.DataFrame({
    "Feature": features,
    "Coefficient": coefficients
})

st.bar_chart(
    importance.set_index("Feature")
)