import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold, cross_validate, train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import load_data, clean_data


def get_train_data():
    df = clean_data(load_data())
    X = df.drop("Outcome", axis=1)
    y = df["Outcome"]

    # Même séparation que le projet : on ignore le test ici
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, y_train


def get_models():
    return {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, class_weight="balanced", random_state=42
        ),
        "SVM": SVC(class_weight="balanced", random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", max_depth=3, learning_rate=0.05,
            max_iter=100, random_state=42
        ),
    }


def compare_models(X_train, y_train):
    # 5 parties, répétées 5 fois = 25 mesures par modèle
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    scoring = {
        "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0),
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, model in get_models().items():
        # Médiane et échelle sont recalculées à chaque découpage
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model)
        ])
        # n_jobs=4 : 4 calculs en parallèle
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=4
        )
        rows.append({
            "model": name,
            "recall": scores["test_recall"].mean(),
            "recall_std": scores["test_recall"].std(),
            "precision": scores["test_precision"].mean(),
            "accuracy": scores["test_accuracy"].mean(),
            "roc_auc": scores["test_roc_auc"].mean(),
        })

    results = pd.DataFrame(rows).sort_values("recall", ascending=False)
    return results.round(4)


def plot_recall(results, path="results/model_comparison.png"):
    plt.figure(figsize=(9, 5))
    plt.bar(results["model"], results["recall"], yerr=results["recall_std"],
            capsize=5, color="#257de0", width=0.6)
    plt.title("Recall moyen des modèles (validation croisée sur le train)")
    plt.xlabel("Modèle")
    plt.ylabel("Recall des diabétiques (moyenne ± écart-type)")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    X_train, y_train = get_train_data()
    print(f"Train : {X_train.shape[0]} personnes")

    results = compare_models(X_train, y_train)
    print("\nComparaison des modèles (triée par recall) :")
    print(results.to_string(index=False))

    # Sauvegarde du tableau et du graphique
    os.makedirs("results", exist_ok=True)
    results.to_csv("results/model_comparison.csv", index=False)
    plot_recall(results)
    print("\nRésultats enregistrés dans le dossier results/")


if __name__ == "__main__":
    main()
