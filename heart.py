# app.py – Heart Disease Prediction Streamlit App (Cleaned & Corrected)

import streamlit as st
import pandas as pd
import os
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# ------------------- Paths ----------------------
DATA_PATH = "heart.csv"
MODEL_PATH = "saved_models/model.pkl"

# ------------------- Load Data ----------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

# ------------------- Train or Load Model ----------------------
@st.cache_resource
def get_model(df):
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        return model

    X = df.drop("HeartDisease", axis=1)
    y = df["HeartDisease"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    st.subheader("📊 Model Evaluation")
    st.write("**Accuracy:**", accuracy_score(y_test, preds))
    st.text("Classification Report:")
    st.code(classification_report(y_test, preds))

    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model

# ------------------- Prediction ----------------------
def predict(model, user_input):
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][prediction]
    return prediction, prob

# ------------------- UI ----------------------

st.set_page_config(page_title="Heart Disease Predictor", layout="centered")
st.title("🫀 Heart Disease Prediction App")
st.markdown("Use this interactive app to predict whether a person is at risk of heart disease based on medical features.")

data = load_data()
model = get_model(data)

st.sidebar.header("Input Features")

# ✅ ONLY include valid columns from the dataset
def user_inputs():
    return {
        "Age": st.sidebar.slider("Age", 20, 80, 45),
        "Sex": st.sidebar.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male"),
        "ChestPainType": st.sidebar.selectbox("Chest Pain Type", [0, 1, 2, 3]),
        "RestingBP": st.sidebar.slider("Resting BP", 80, 200, 120),
        "Cholesterol": st.sidebar.slider("Cholesterol", 100, 600, 250),
        "FastingBS": st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1]),
        "RestingECG": st.sidebar.selectbox("Resting ECG", [0, 1, 2]),
        "MaxHR": st.sidebar.slider("Max Heart Rate", 70, 210, 150),
        "ExerciseAngina": st.sidebar.selectbox("Exercise-induced Angina", [0, 1]),
        "Oldpeak": st.sidebar.slider("ST Depression", 0.0, 6.0, 1.0),
        "ST_Slope": st.sidebar.selectbox("Slope", [0, 1, 2])
    }

user_input = user_inputs()

if st.button("🧠 Predict"):
    prediction, prob = predict(model, user_input)
    st.subheader("🎯 Prediction Result")
    st.success("Heart Disease Detected" if prediction == 1 else "No Heart Disease")
    st.write(f"Confidence: **{prob:.2%}**")

