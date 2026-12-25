import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score
)

from src.model import train_model, THRESHOLD
from src.preprocessing import load_data, clean_data, split_and_scale


def evaluate_version(name, model, threshold, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    _, false_alerts, missed, _ = confusion_matrix(y_test, y_pred).ravel()

    return {
        "version": name,
        "threshold": threshold,
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "missed_diabetics": missed,
        "false_alerts": false_alerts,
    }


def plot_results(results, path="results/final_comparison.png"):
    data = results.set_index("version")[["recall", "precision", "accuracy"]]
    data.columns = ["Recall", "Précision", "Accuracy"]

    ax = data.plot(kind="bar", figsize=(9, 5), rot=0, width=0.75,
                   color=["#257de0", "#f47230", "#00b894"], edgecolor="white")
    # Affiche la valeur au-dessus de chaque barre
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=2)

    ax.set_title("Comparaison des 3 versions sur le test")
    ax.set_xlabel("Version")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.15)
    ax.legend(title="Métrique", loc="upper center", ncol=3)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    # Même préparation des données pour les 3 versions
    df = clean_data(load_data())
    X_train, X_test, y_train, y_test, _, _ = split_and_scale(df)

    # Modèle de départ, sans équilibrage
    start_model = RandomForestClassifier(
        n_estimators=100, max_depth=6, random_state=42
    )
    start_model.fit(X_train, y_train)

    # Modèle actuel du projet
    current_model = train_model(X_train, y_train)

    # Le seuil a été choisi sur le train : on ne le change plus ici
    results = pd.DataFrame([
        evaluate_version("Départ", start_model, 0.50, X_test, y_test),
        evaluate_version("class_weight", current_model, 0.50, X_test, y_test),
        evaluate_version("Version finale", current_model, THRESHOLD, X_test, y_test),
    ]).round(4)

    print("\nComparaison finale sur le test :")
    print(results.to_string(index=False))

    # Sauvegarde du tableau et du graphique
    os.makedirs("results", exist_ok=True)
    results.to_csv("results/final_comparison.csv", index=False)
    plot_results(results)
    print("\nRésultats enregistrés dans le dossier results/")


if __name__ == "__main__":
    main()
