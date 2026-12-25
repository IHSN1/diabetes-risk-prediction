from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, precision_score, recall_score, roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def evaluate_model(model, X_test, y_test, threshold):
    y_prob = model.predict_proba(X_test)[:, 1]
    # Diabétique si le score est supérieur ou égal au seuil
    y_pred = (y_prob >= threshold).astype(int)
    _, false_alerts, missed, _ = confusion_matrix(y_test, y_pred).ravel()

    print("\n📊 === ÉVALUATION DU MODÈLE ===")
    print(f"  Seuil     : {threshold:.2f}")
    print(f"  Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"  Précision : {precision_score(y_test, y_pred):.4f}")
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC   : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"  Diabétiques ratées : {missed}")
    print(f"  Fausses alertes    : {false_alerts}")
    print("\n", classification_report(y_test, y_pred,
          target_names=["Non-diabétique", "Diabétique"]))

    return y_pred


def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Non-diabétique", "Diabétique"],
                yticklabels=["Non-diabétique", "Diabétique"])
    plt.title("Matrice de Confusion")
    plt.ylabel("Valeur Réelle")
    plt.xlabel("Valeur Prédite")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()
    print("✅ Matrice de confusion sauvegardée")


def plot_feature_importance(model, feature_names):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.title("Importance des Variables (Random Forest)")
    plt.bar(range(len(feature_names)),
            importances[indices], color="steelblue")
    plt.xticks(range(len(feature_names)),
               [feature_names[i] for i in indices], rotation=45)
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.show()
    print("✅ Importance des features sauvegardée")