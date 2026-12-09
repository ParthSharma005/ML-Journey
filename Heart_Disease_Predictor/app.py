import joblib
import pandas as pd
import streamlit as st

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

st.title("❤️ Heart Disease Predictor")

age = st.number_input("Age", 18, 100, 50)
sex = st.selectbox("Sex", ["M", "F"])
cp = st.selectbox("Chest pain type", ["ASY", "ATA", "NAP", "TA"])
bp = st.number_input("Resting BP (mm Hg)", 50, 250, 120)
chol = st.number_input("Cholesterol (mg/dl)", 50, 700, 200)
fbs = st.selectbox("Fasting blood sugar > 120?", [0, 1])
ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
hr = st.number_input("Max heart rate", 60, 220, 140)
angina = st.selectbox("Exercise angina", ["N", "Y"])
oldpeak = st.number_input("Oldpeak", -3.0, 7.0, 0.0, step=0.1)
slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    row = dict.fromkeys(columns, 0)
    row.update(Age=age, RestingBP=bp, Cholesterol=chol, FastingBS=fbs, MaxHR=hr, Oldpeak=oldpeak)
    for key in [f"Sex_{sex}", f"ChestPainType_{cp}", f"RestingECG_{ecg}",
                f"ExerciseAngina_{angina}", f"ST_Slope_{slope}"]:
        if key in row:
            row[key] = 1

    X = pd.DataFrame([row])[columns]
    num = list(scaler.feature_names_in_)
    X[num] = scaler.transform(X[num])

    if model.predict(X)[0] == 1:
        st.error("High risk of heart disease")
    else:
        st.success("Low risk of heart disease")
    st.write(f"Probability: {model.predict_proba(X)[0][1]:.0%}")

st.caption("Educational use only — not medical advice.")
