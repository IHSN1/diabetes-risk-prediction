from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Seuil de décision choisi avec src/choose_threshold.py
THRESHOLD = 0.40


def train_model(X_train, y_train):
    # class_weight="balanced" donne plus de poids aux diabétiques, moins nombreux
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)
    print("✅ Modèle Random Forest entraîné")
    return model


def save_model(model, scaler, threshold, path="models/random_forest.pkl"):
    os.makedirs("models", exist_ok=True)
    # Le seuil est enregistré avec le modèle
    joblib.dump({"model": model, "scaler": scaler, "threshold": threshold}, path)
    print(f"✅ Modèle sauvegardé → {path}")


def load_model(path="models/random_forest.pkl"):
    data = joblib.load(path)
    return data["model"], data["scaler"], data["threshold"]