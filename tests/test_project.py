import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score
from sklearn.model_selection import train_test_split

from src.explain import explain_patient
from src.model import load_model
from src.preprocessing import load_data, clean_data, split_and_scale


def test_zeros_impossibles_deviennent_nan():
    # Une patiente avec toutes les mesures à 0
    df = pd.DataFrame([{
        "Pregnancies": 0, "Glucose": 0, "BloodPressure": 0, "SkinThickness": 0,
        "Insulin": 0, "BMI": 0, "DiabetesPedigreeFunction": 0.5, "Age": 30
    }])
    result = clean_data(df)

    columns = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    assert result[columns].isna().all().all()
    # 0 grossesse est une vraie valeur
    assert result["Pregnancies"].iloc[0] == 0


def test_medianes_calculees_sur_le_train_seulement():
    df = clean_data(load_data())
    preprocessor = split_and_scale(df)[4]
    medians = preprocessor.named_steps["imputer"].statistics_

    # Même séparation que le projet
    X = df.drop("Outcome", axis=1)
    X_train, _ = train_test_split(
        X, test_size=0.2, random_state=42, stratify=df["Outcome"]
    )
    assert np.allclose(medians, X_train.median())
    # Avec le test en plus, les médianes seraient différentes
    assert not np.allclose(medians, X.median())


def test_seuil_enregistre_est_0_40():
    _, _, threshold = load_model()
    assert threshold == pytest.approx(0.40)


def test_points_shap_donnent_le_score_final():
    model, scaler, _ = load_model()
    patient = pd.DataFrame([{
        "Pregnancies": 1, "Glucose": 165, "BloodPressure": 70, "SkinThickness": 0,
        "Insulin": 0, "BMI": 36, "DiabetesPedigreeFunction": 0.5, "Age": 24
    }])
    start_score, final_score, table = explain_patient(model, scaler, patient)
    assert start_score + table["points"].sum() == pytest.approx(final_score)


def test_recall_au_moins_0_80_sur_le_test():
    model, scaler, threshold = load_model()
    df = clean_data(load_data())
    y_test = split_and_scale(df)[3]

    # Patientes du test, préparées avec le scaler enregistré
    X_test = df.loc[y_test.index].drop("Outcome", axis=1)
    scores = model.predict_proba(scaler.transform(X_test))[:, 1]
    y_pred = (scores >= threshold).astype(int)
    assert recall_score(y_test, y_pred) >= 0.80
