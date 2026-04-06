import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path="data/diabetes.csv"):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    """
    Les colonnes suivantes ne peuvent pas avoir 0 comme valeur réelle :
    Glucose, BloodPressure, SkinThickness, Insulin, BMI
    On remplace les 0 par la médiane de chaque colonne.
    """
    cols_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

    for col in cols_with_zeros:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())

    print("✅ Données nettoyées — valeurs manquantes traitées")
    print(f"   Shape : {df.shape}")
    return df


def split_and_scale(df):
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"✅ Split : {X_train.shape[0]} train / {X_test.shape[0]} test")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns.tolist()