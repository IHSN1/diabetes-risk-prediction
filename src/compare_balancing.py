import os
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

from src.compare_models import get_train_data


def make_pipeline(sampler=None, class_weight=None):
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    # Le Pipeline de imblearn équilibre seulement les données d'apprentissage
    if sampler is not None:
        steps.append(("sampler", sampler))

    steps.append(("model", RandomForestClassifier(
        n_estimators=300, max_depth=6, class_weight=class_weight, random_state=42
    )))
    return Pipeline(steps)


def get_methods():
    return {
        "Aucune": make_pipeline(),
        "class_weight": make_pipeline(class_weight="balanced"),
        "SMOTE": make_pipeline(sampler=SMOTE(random_state=42)),
        "Undersampling": make_pipeline(sampler=RandomUnderSampler(random_state=42)),
    }


def count_classes(X_train, y_train):
    # SMOTE n'accepte pas les NaN : on remplit et on normalise avant
    prepare = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    X_ready = prepare.fit_transform(X_train)

    _, y_smote = SMOTE(random_state=42).fit_resample(X_ready, y_train)
    _, y_under = RandomUnderSampler(random_state=42).fit_resample(X_ready, y_train)

    rows = []
    for name, y in [("Avant", y_train), ("Après SMOTE", y_smote),
                    ("Après undersampling", y_under)]:
        rows.append({
            "Train": name,
            "Non-diabétiques": (y == 0).sum(),
            "Diabétiques": (y == 1).sum(),
        })
    return pd.DataFrame(rows)


def compare_methods(X_train, y_train):
    # Même validation croisée que compare_models.py
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    scoring = {
        "recall": "recall",
        "precision": make_scorer(precision_score, zero_division=0),
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, pipeline in get_methods().items():
        # n_jobs=4 : 4 calculs en parallèle
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=4
        )
        rows.append({
            "method": name,
            "recall": scores["test_recall"].mean(),
            "recall_std": scores["test_recall"].std(),
            "precision": scores["test_precision"].mean(),
            "accuracy": scores["test_accuracy"].mean(),
            "roc_auc": scores["test_roc_auc"].mean(),
        })

    results = pd.DataFrame(rows).sort_values("recall", ascending=False)
    return results.round(4)


def plot_results(results, path="results/balancing_comparison.png"):
    data = results.set_index("method")[["recall", "precision"]]
    data.columns = ["Recall", "Précision"]

    ax = data.plot(kind="bar", figsize=(9, 5), rot=0, width=0.7,
                   color=["#257de0", "#f47230"], edgecolor="white")
    # Affiche la valeur au-dessus de chaque barre
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=2)

    ax.set_title("Recall et précision selon la méthode d'équilibrage\n"
                 "(Random Forest, validation croisée sur le train)")
    ax.set_xlabel("Méthode d'équilibrage")
    ax.set_ylabel("Score moyen")
    ax.set_ylim(0, 1)
    ax.legend(title="Métrique")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    X_train, y_train = get_train_data()

    print("\nNombre de patientes par classe dans le train :")
    print(count_classes(X_train, y_train).to_string(index=False))

    results = compare_methods(X_train, y_train)
    print("\nComparaison des méthodes (triée par recall) :")
    print(results.to_string(index=False))

    # Sauvegarde du tableau et du graphique
    os.makedirs("results", exist_ok=True)
    results.to_csv("results/balancing_comparison.csv", index=False)
    plot_results(results)
    print("\nRésultats enregistrés dans le dossier results/")


if __name__ == "__main__":
    main()
