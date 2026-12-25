import sys
import os
sys.path.append(os.path.dirname(__file__))

from src.preprocessing import load_data, clean_data, split_and_scale
from src.model import train_model, save_model, THRESHOLD
from src.evaluate import evaluate_model, plot_confusion_matrix, plot_feature_importance


def main():
    print("=" * 50)
    print("  PROJET DATA MINING — PRÉDICTION DU DIABÈTE")
    print("=" * 50)

    # 1. Chargement
    print("\n📂 Chargement des données...")
    df = load_data("data/diabetes.csv")
    print(f"   Shape : {df.shape}")
    print(df.head())

    # 2. Nettoyage
    print("\n🧹 Prétraitement...")
    df = clean_data(df)

    # 3. Split & Normalisation
    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df)

    # 4. Entraînement
    print("\n🌳 Entraînement du modèle...")
    model = train_model(X_train, y_train)

    # 5. Évaluation
    y_pred = evaluate_model(model, X_test, y_test, THRESHOLD)

    # 6. Visualisations
    print("\n📈 Génération des graphiques...")
    plot_confusion_matrix(y_test, y_pred)
    plot_feature_importance(model, feature_names)

    # 7. Sauvegarde
    save_model(model, scaler, THRESHOLD)

    print("\n✅ Projet terminé avec succès !")


if __name__ == "__main__":
    main()