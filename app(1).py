
import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("model.pkl")

# Class names
class_names = ["Setosa", "Versicolor", "Virginica"]

st.set_page_config(
    page_title="AI Model Deployment Dashboard",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Model Deployment Dashboard")
st.write("Enter Iris flower measurements to get a real-time prediction.")

st.subheader("Iris Flower Measurements")

sl = st.number_input("Sepal Length (cm)", min_value=0.0, value=5.1)
sw = st.number_input("Sepal Width (cm)", min_value=0.0, value=3.5)
pl = st.number_input("Petal Length (cm)", min_value=0.0, value=1.4)
pw = st.number_input("Petal Width (cm)", min_value=0.0, value=0.2)

if st.button("Predict 🌸"):

    input_data = np.array([[sl, sw, pl, pw]])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    predicted_class = class_names[prediction]
    confidence = probabilities[prediction] * 100

    st.success(f"Predicted Class: {predicted_class}")
    st.info(f"Prediction Confidence: {confidence:.2f}%")

    st.subheader("Class Probabilities")

    for name, probability in zip(class_names, probabilities):
        st.write(f"{name}: {probability * 100:.2f}%")
