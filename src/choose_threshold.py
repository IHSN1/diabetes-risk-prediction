import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.compare_models import get_train_data

# Règle : détecter au moins 85 % des diabétiques
MIN_RECALL = 0.85
THRESHOLDS = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def get_scores(X_train, y_train):
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=300, max_depth=6, class_weight="balanced", random_state=42
        ))
    ])
    # Chaque patiente est notée par un modèle qui ne l'a pas vue
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probas = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )
    return probas[:, 1]  # colonne des diabétiques


def compare_thresholds(y_train, scores):
    rows = []
    for threshold in THRESHOLDS:
        y_pred = (scores >= threshold).astype(int)
        _, false_alerts, missed, _ = confusion_matrix(y_train, y_pred).ravel()
        rows.append({
            "threshold": threshold,
            "recall": recall_score(y_train, y_pred),
            "precision": precision_score(y_train, y_pred, zero_division=0),
            "accuracy": accuracy_score(y_train, y_pred),
            "missed_diabetics": missed,
            "false_alerts": false_alerts,
        })
    return pd.DataFrame(rows)


def choose_threshold(results):
    # On garde les seuils qui respectent la règle
    valid = results[results["recall"] >= MIN_RECALL]
    if valid.empty:
        return None
    # Puis on prend la meilleure précision
    return valid.loc[valid["precision"].idxmax(), "threshold"]


def plot_thresholds(results, chosen, path="results/threshold_comparison.png"):
    plt.figure(figsize=(9, 5))
    plt.plot(results["threshold"], results["recall"],
             marker="o", linewidth=2, color="#257de0", label="Recall")
    plt.plot(results["threshold"], results["precision"],
             marker="o", linewidth=2, color="#f47230", label="Précision")
    plt.axhline(MIN_RECALL, color="gray", linestyle="--",
                label=f"Recall minimum ({MIN_RECALL:.2f})")
    if chosen is not None:
        plt.axvline(chosen, color="black", linestyle=":",
                    label=f"Seuil choisi ({chosen:.2f})")

    plt.title("Recall et précision selon le seuil (validation croisée sur le train)")
    plt.xlabel("Seuil de décision")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    X_train, y_train = get_train_data()
    scores = get_scores(X_train, y_train)

    results = compare_thresholds(y_train, scores)
    print("\nComparaison des seuils :")
    print(results.round(4).to_string(index=False))

    chosen = choose_threshold(results)
    if chosen is None:
        print(f"\nAucun seuil n'atteint un recall de {MIN_RECALL:.2f}.")
    else:
        print(f"\nSeuil choisi : {chosen:.2f}")

    # Sauvegarde du tableau et du graphique
    os.makedirs("results", exist_ok=True)
    results.round(4).to_csv("results/threshold_comparison.csv", index=False)
    plot_thresholds(results, chosen)
    print("\nRésultats enregistrés dans le dossier results/")


if __name__ == "__main__":
    main()
