import streamlit as st
import pandas as pd
import matplotlib
import sys
import os

matplotlib.use("Agg")  # graphiques sans fenêtre, nécessaire sur un serveur

# Racine du projet, à partir de l'emplacement de app.py
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)
from src.model import load_model
from src.explain import explain_patient, plot_patient

# Exemples qui remplissent le formulaire
EXAMPLES = {
    "Risque faible": {
        "Pregnancies": 1, "Glucose": 120, "BloodPressure": 70, "SkinThickness": 20,
        "Insulin": 80, "BMI": 25.0, "DiabetesPedigreeFunction": 0.5, "Age": 30
    },
    "Proche du seuil": {
        "Pregnancies": 1, "Glucose": 105, "BloodPressure": 70, "SkinThickness": 20,
        "Insulin": 0, "BMI": 35.0, "DiabetesPedigreeFunction": 0.5, "Age": 30
    },
    "Risque élevé": {
        "Pregnancies": 1, "Glucose": 165, "BloodPressure": 70, "SkinThickness": 0,
        "Insulin": 0, "BMI": 36.0, "DiabetesPedigreeFunction": 0.5, "Age": 24
    },
}


def fill_form(name):
    # Copie les valeurs de l'exemple dans le formulaire
    for column, value in EXAMPLES[name].items():
        st.session_state[column] = value


# --- Chargement du modèle ---
@st.cache_resource
def get_model():
    return load_model(os.path.join(BASE_DIR, "models", "random_forest.pkl"))


st.set_page_config(page_title="Dépistage du risque de diabète", page_icon="🩺", layout="centered")

st.title("🩺 Dépistage du risque de diabète")
st.write("Cette application calcule un score de risque de diabète à partir de 8 informations "
         "sur une patiente, puis explique ce score.")
st.warning("**Démonstration académique. Ceci n'est pas un diagnostic médical.**")

model, scaler, threshold = get_model()

# Valeurs de départ du formulaire
if "Glucose" not in st.session_state:
    fill_form("Risque faible")

# --- Exemples ---
st.subheader("Exemples")
st.write("Choisissez un exemple pour remplir le formulaire, puis cliquez sur « Calculer le score ».")
for column, name in zip(st.columns(3), EXAMPLES):
    column.button(name, on_click=fill_form, args=(name,), width="stretch")

# --- Formulaire ---
st.subheader("Données de la patiente")
st.write("Si une mesure (glucose, pression, peau, insuline, IMC) est inconnue, laissez 0.")

col1, col2 = st.columns(2)

# key : nom de la colonne du dataset, utilisé aussi dans st.session_state
with col1:
    st.number_input("Nombre de grossesses", 0, 20, key="Pregnancies")
    st.number_input("Glucose (mg/dL)", 0, 300, key="Glucose")
    st.number_input("Pression artérielle (mm Hg)", 0, 150, key="BloodPressure")
    st.number_input("Épaisseur peau (mm)", 0, 100, key="SkinThickness")

with col2:
    st.number_input("Insuline (mu U/ml)", 0, 900, key="Insulin")
    st.number_input("IMC (BMI)", 0.0, 70.0, key="BMI")
    st.number_input("Diabetes Pedigree Function", 0.0, 3.0, key="DiabetesPedigreeFunction")
    st.number_input("Âge", 21, 120, key="Age")

st.caption("Diabetes Pedigree Function : indice des antécédents familiaux de diabète. "
           "Plus il est élevé, plus ces antécédents sont importants.")

# --- Résultat ---
if st.button("🔍 Calculer le score", type="primary", width="stretch"):
    # Une ligne avec les mêmes colonnes que le dataset
    columns = EXAMPLES["Risque faible"].keys()
    patient = pd.DataFrame([{column: st.session_state[column] for column in columns}])
    _, final_score, table = explain_patient(model, scaler, patient)

    # Arrondi vers le bas : 39,9 ne doit pas s'afficher 40 si le seuil est 40
    score = int(final_score)
    threshold_score = round(threshold * 100)

    st.divider()
    st.subheader(f"Score de risque : {score}/100")
    st.progress(score, text=f"Score : {score}/100 | Seuil : {threshold_score}/100")

    # Risque si le score est supérieur ou égal au seuil
    if final_score >= threshold * 100:
        st.error("**Risque détecté**\n\n"
                 "À confirmer par une analyse de sang et un professionnel de santé.")
    else:
        st.success("**Risque non détecté**\n\n"
                   "Un score bas n'exclut pas un diabète.")

    # --- Explication ---
    st.subheader("Pourquoi ce score ?")
    effects = []
    for _, row in table.head(2).iterrows():
        direction = "augmente" if row["points"] > 0 else "diminue"
        effects.append(f"**{row['variable']}** ({direction} le score)")
    st.write("Les 2 variables qui ont le plus d'effet : " + " et ".join(effects) + ".")

    # path=None : aucun fichier n'est enregistré
    fig = plot_patient(final_score, table, threshold, path=None)
    fig.axes[0].set_title("Effet de chaque variable sur le score")
    st.pyplot(fig)

# --- À propos ---
st.divider()
with st.expander("À propos du modèle"):
    st.markdown("""
- **Modèle :** Random Forest
- **Données :** 768 patientes (Pima Indians Diabetes), dont 154 gardées pour le test
- **Recall : 85 %** (46 diabétiques détectées sur 54)
- **Précision : 57,5 %** (plus de 4 alertes sur 10 sont fausses)
- **Accuracy : 73 %**

**Limites principales**
- Les données viennent d'un seul groupe : des femmes Pima d'au moins 21 ans. Le modèle peut se tromper sur d'autres personnes.
- Le jeu de données est petit, donc les résultats restent approximatifs.
- Le modèle rate environ 15 % des diabétiques du test.
- Une mesure inconnue est remplacée par la médiane, ce qui rend le score moins précis.
- L'explication décrit le calcul du modèle, pas les causes de la maladie.
""")
