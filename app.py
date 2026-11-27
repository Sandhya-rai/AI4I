import shap
import matplotlib.pyplot as plt
# Import required libraries
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
# Load the trained Random Forest model

model_path = Path(__file__).parent / "notebooks" / "random_forest_model.pkl"

model = joblib.load(model_path)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

explainer = shap.TreeExplainer(classifier)
# Application title and description

st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide")

st.title("AI-Based Predictive Maintenance System")

with st.sidebar:
    st.header("About the Project")

    st.write("Explainable AI-Based Predictive Maintenance System")

    st.divider()

    st.subheader("Model Information")

    st.write("Algorithm: Random Forest")
    st.write("Dataset: AI4I 2020")
    st.write("Task: Binary Classification")
    st.write("Explainability: SHAP")

    st.divider()

    st.subheader("Model Performance")

    st.metric("Accuracy", "99.15%")
    st.metric("Precision", "94.74%")
    st.metric("Recall", "79.41%")
    st.metric("F1-Score", "86.40%")

    st.caption("Performance measured on the held-out test dataset.")

st.markdown("""
This application uses a trained Random Forest model
to identify potential machine failures based on
industrial operating conditions.
""")

st.divider()
# Collect machine operating conditions

st.header("Machine Operating Conditions")

col1, col2 = st.columns(2)

with col1:
    machine_type = st.selectbox(
        "Machine Type", ["L", "M", "H"]
    )

    air_temp = st.number_input(
        "Air Temperature (K)", min_value=0.0, value=300.0)

    process_temp = st.number_input(
        "Process Temperature (K)", min_value=0.0, value=310.0 )

with col2:
    speed = st.number_input(
        "Rotational Speed (rpm)", min_value=0, value=1500 )

    torque = st.number_input(
        "Torque (Nm)", min_value=0.0, value=40.0)

    tool_wear = st.number_input(
        "Tool Wear (min)", min_value=0, value=100  )
    # Calculate engineered features

temp_diff = process_temp - air_temp

power = torque * speed * 2 * np.pi / 60

wear_strain = tool_wear * torque

st.divider()

st.subheader("Engineered Features")

st.write("Additional features calculated from the machine operating conditions.")

feature1, feature2, feature3 = st.columns(3)

with feature1:
    st.metric("Temperature Difference", f"{temp_diff:.2f} K")

with feature2:
    st.metric("Mechanical Power", f"{power/1000:.2f}kW")

with feature3:
    st.metric("Tool Wear Strain", f"{wear_strain:.2f}")
# Prepare input data for the model

input_data = pd.DataFrame({
    "Type": [machine_type],
    "Air temperature [K]": [air_temp],
    "Process temperature [K]": [process_temp],
    "Rotational speed [rpm]": [speed],
    "Torque [Nm]": [torque],
    "Tool wear [min]": [tool_wear],
    "Temperature Difference": [temp_diff],
    "Mechanical Power [W]": [power],
    "Tool Wear Strain": [wear_strain]})
# Generate machine failure prediction

st.divider()

if st.button("Predict Machine Failure"):

    if air_temp <= 0 or process_temp <= 0:
        st.error("Temperature must be greater than 0 K.")
        st.stop()

    if process_temp <= air_temp:
        st.error("Process temperature must be greater than air temperature.")
        st.stop()

    if speed <= 0:
        st.error("Rotational speed must be greater than zero.")
        st.stop()

    if torque <= 0:
        st.error("Torque must be greater than zero.")
        st.stop()

    if tool_wear < 0:
        st.error("Tool wear cannot be negative.")
        st.stop()

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0][1]

    st.header("Prediction Results")

    if prediction == 1:
        st.error("Potential Machine Failure Detected!")
    else:
        st.success("Predicted Normal Operation")

    st.metric(
        "Model Failure Probability",
        f"{probability:.2%}" )

    st.progress(float(probability))

    st.caption(
        "This prediction is for demonstration purposes "
        "and is not a guarantee of machine safety.")

    st.divider()

    st.header("Prediction Explanation (SHAP)")

    st.write(
        "The chart below explains how individual features "
        "contribute to the machine failure prediction.")

    processed_input = preprocessor.transform(input_data)

    feature_names = preprocessor.get_feature_names_out()

    shap_values = explainer(processed_input)

    failure_explanation = shap.Explanation(
        values=shap_values.values[0, :, 1],
        base_values=shap_values.base_values[0, 1],
        data=processed_input[0],
        feature_names=feature_names )

    fig = plt.figure(figsize=(10, 6))

    shap.plots.waterfall(
        failure_explanation,
        max_display=11,
        show=False)

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Red bars increase the model's failure prediction, "
        "while blue bars decrease it.")