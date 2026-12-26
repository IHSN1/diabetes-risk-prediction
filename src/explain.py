import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from matplotlib.patches import Patch

from src.model import load_model
from src.preprocessing import load_data, clean_data, split_and_scale

# Noms des variables en français
FRENCH_NAMES = {
    "Pregnancies": "Grossesses",
    "Glucose": "Glucose",
    "BloodPressure": "Pression artérielle",
    "SkinThickness": "Épaisseur de peau",
    "Insulin": "Insuline",
    "BMI": "IMC",
    "DiabetesPedigreeFunction": "Antécédents familiaux",
    "Age": "Âge",
}


def explain_patient(model, scaler, patient):
    """
    Explique le score d'une patiente (DataFrame d'une ligne).
    Retourne le score de départ, le score final et le tableau des points.
    Les scores et les points sont sur 100.
    """
    patient = clean_data(patient)
    patient_scaled = scaler.transform(patient)

    # [0, :, 1] : première ligne, toutes les variables, classe diabétique
    explainer = shap.TreeExplainer(model)
    points = explainer.shap_values(patient_scaled)[0, :, 1] * 100
    start_score = explainer.expected_value[1] * 100
    final_score = model.predict_proba(patient_scaled)[0][1] * 100

    # Une mesure manquante est affichée "inconnue"
    values = ["inconnue" if pd.isna(v) else f"{v:g}" for v in patient.iloc[0]]

    table = pd.DataFrame({
        "variable": [FRENCH_NAMES[col] for col in patient.columns],
        "valeur": values,
        "points": points,
    })
    # Du plus grand effet au plus petit, sans tenir compte du signe
    table = table.sort_values("points", key=abs, ascending=False)
    return start_score, final_score, table.reset_index(drop=True)


def explain_global(model, X_test, feature_names):
    # Effet moyen de chaque variable, sans tenir compte du signe
    explainer = shap.TreeExplainer(model)
    points = explainer.shap_values(X_test)[:, :, 1] * 100

    table = pd.DataFrame({
        "variable": [FRENCH_NAMES[col] for col in feature_names],
        "points_moyens": np.abs(points).mean(axis=0),
    })
    table = table.sort_values("points_moyens", ascending=False)
    return table.reset_index(drop=True)


def plot_global(table, path="results/shap_importance.png"):
    data = table[::-1]  # la plus importante en haut

    plt.figure(figsize=(9, 5))
    bars = plt.barh(data["variable"], data["points_moyens"], color="#257de0", height=0.6)
    plt.bar_label(bars, fmt="%.1f", padding=3)
    plt.title("Effet moyen de chaque variable sur le score (test)")
    plt.xlabel("Effet moyen en points (score sur 100)")
    plt.ylabel("Variable")
    plt.margins(x=0.1)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_patient(final_score, table, threshold, path="results/shap_patient_example.png"):
    data = table[::-1]  # le plus grand effet en haut
    labels = data["variable"] + " (" + data["valeur"] + ")"
    # Rouge : augmente le score, bleu : diminue le score
    colors = ["#ec4647" if p > 0 else "#257de0" for p in data["points"]]

    fig = plt.figure(figsize=(9, 5))
    bars = plt.barh(labels, data["points"], color=colors, height=0.6)
    plt.bar_label(bars, labels=[f"{p:+.0f}" for p in data["points"]], padding=3)
    plt.axvline(0, color="black", linewidth=1)
    plt.title(f"Exemple d'une patiente : score {final_score:.0f}/100 "
              f"(seuil : {threshold * 100:.0f}/100)")
    plt.xlabel("Effet sur le score (en points)")
    plt.ylabel("Variable (valeur)")
    plt.legend(handles=[
        Patch(color="#ec4647", label="Augmente le score"),
        Patch(color="#257de0", label="Diminue le score"),
    ], loc="lower right")
    plt.margins(x=0.1)
    plt.tight_layout()
    # path=None : la figure n'est pas enregistrée (pour l'application)
    if path is not None:
        plt.savefig(path)
    plt.close()
    return fig


def main():
    model, scaler, threshold = load_model()
    os.makedirs("results", exist_ok=True)

    # 1. Explication générale sur le test (même séparation que le projet)
    df = clean_data(load_data())
    _, X_test, _, _, _, feature_names = split_and_scale(df)
    importance = explain_global(model, X_test, feature_names)
    importance.round(2).to_csv("results/shap_importance.csv", index=False)
    plot_global(importance)

    print("\nEffet moyen de chaque variable (points sur 100) :")
    print(importance.round(2).to_string(index=False))

    # 2. Explication d'une patiente (0 = mesure inconnue)
    patient = pd.DataFrame([{
        "Pregnancies": 1,
        "Glucose": 165,
        "BloodPressure": 70,
        "SkinThickness": 0,
        "Insulin": 0,
        "BMI": 36,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 24
    }])
    start_score, final_score, table = explain_patient(model, scaler, patient)
    plot_patient(final_score, table, threshold)

    print("\nExplication de la patiente (points sur 100) :")
    print(table.to_string(index=False, formatters={"points": "{:+.1f}".format}))

    # 3. Vérification : départ + somme des points = score du modèle
    total = start_score + table["points"].sum()
    print(f"\nScore de départ          : {start_score:.2f}")
    print(f"Somme des points         : {table['points'].sum():+.2f}")
    print(f"Départ + points          : {total:.2f}")
    print(f"Score de predict_proba   : {final_score:.2f}")
    print("Vérification             :", "OK" if np.isclose(total, final_score) else "ERREUR")


if __name__ == "__main__":
    main()
