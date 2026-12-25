import streamlit as st
import pandas as pd
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.model import load_model
from src.preprocessing import clean_data

st.set_page_config(page_title="Prédiction Diabète", page_icon="🩺", layout="centered")

st.title("🩺 Prédiction du Diabète")
st.markdown("Entrez les informations médicales du patient pour obtenir une prédiction.")

# --- Chargement du modèle ---
@st.cache_resource
def get_model():
    return load_model("models/random_forest.pkl")

model, scaler, threshold = get_model()

# --- Formulaire ---
st.subheader("Données du patient")
st.write("Si une mesure (glucose, pression, peau, insuline, IMC) est inconnue, laissez 0.")

col1, col2 = st.columns(2)

with col1:
    pregnancies     = st.number_input("Nombre de grossesses",       0, 20, 1)
    glucose         = st.number_input("Glucose (mg/dL)",            0, 300, 120)
    blood_pressure  = st.number_input("Pression artérielle (mm Hg)",0, 150, 70)
    skin_thickness  = st.number_input("Épaisseur peau (mm)",        0, 100, 20)

with col2:
    insulin         = st.number_input("Insuline (mu U/ml)",         0, 900, 80)
    bmi             = st.number_input("IMC (BMI)",                  0.0, 70.0, 25.0)
    dpf             = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age             = st.number_input("Âge",                        1, 120, 30)

# --- Prédiction ---
if st.button("🔍 Prédire", use_container_width=True):
    # Une ligne avec les mêmes colonnes que le dataset
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])
    # Les 0 inconnus deviennent NaN, puis la médiane du train
    input_data = clean_data(input_data)
    input_scaled = scaler.transform(input_data)
    probability = model.predict_proba(input_scaled)[0][1]

    st.divider()
    # Risque si le score est supérieur ou égal au seuil
    if probability >= threshold:
        st.error(f"⚠️ **Risque de diabète détecté**\n\nProbabilité : **{probability:.1%}**")
    else:
        st.success(f"✅ **Pas de diabète détecté**\n\nProbabilité de diabète : **{probability:.1%}**")

    st.progress(float(probability), text=f"Score de risque : {probability:.1%}")
    st.caption(f"Seuil de décision : {threshold:.0%}")

st.divider()
st.caption("Modèle : Random Forest | Dataset : Pima Indians Diabetes")