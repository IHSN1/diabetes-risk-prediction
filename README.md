# Dépistage du risque de diabète par Machine Learning

Application qui calcule un score de risque de diabète à partir de 8 informations médicales, puis explique ce score variable par variable.

**Résultat principal : le modèle détecte 85 % des diabétiques du jeu de test, contre 52 % dans la version initiale.**

Application en ligne : [ouvrir la démonstration](https://diabetes-risk-prediction-cregyrzmmamzp4vtzuz8al.streamlit.app/)

> Projet académique. Cette application n'est pas un outil de diagnostic médical.

## Contexte

La première version de ce projet a été réalisée en groupe, dans le cadre d'un cours de Data Mining, par Aya Laaouine, Ihssane Moulabbi et Kawtar Boutaskiouin.

Ce dépôt contient la version améliorée individuellement par Ihssane Moulabbi : correction du prétraitement, comparaison des modèles, amélioration du recall, explication des prédictions, tests et mise en ligne.

## Problème

La version initiale avait une accuracy de 74 %, mais elle ne détectait pas 26 diabétiques sur 54. En dépistage, ne pas détecter une personne malade est plus grave que donner une fausse alerte, qui peut être vérifiée par une analyse de sang.

L'objectif fixé est donc un **recall d'au moins 85 %** en validation croisée, avec la meilleure précision possible.

## Résultats

Résultats sur les 154 patientes du jeu de test, dont 54 diabétiques :

| Métrique | Version initiale | Version finale |
|---|---|---|
| Recall | 51,9 % | **85,2 %** |
| Diabétiques non détectées | 26 sur 54 | **8 sur 54** |
| Fausses alertes | 14 sur 100 | 34 sur 100 |
| Précision | 66,7 % | 57,5 % |
| F1-score | 0,58 | 0,69 |
| Accuracy | 74,0 % | 72,7 % |
| ROC-AUC | 0,82 | 0,82 |

Le ROC-AUC reste stable : le gain de recall vient surtout d'un meilleur compromis entre les diabétiques non détectées et les fausses alertes.

![Comparaison des versions](results/final_comparison.png)

## Démarche et décisions

### 1. Préparation des données

- Les valeurs 0 impossibles (glucose, pression artérielle, épaisseur de peau, insuline, IMC) sont traitées comme des valeurs manquantes.
- La médiane et la normalisation sont apprises sur le jeu d'entraînement seulement, pour éviter une fuite de données.

### 2. Choix du modèle

Comparaison sur le jeu d'entraînement par validation croisée (5 groupes, 5 répétitions) :

| Modèle | Recall | Précision | ROC-AUC |
|---|---|---|---|
| SVM | 76,4 % | 62,8 % | 0,84 |
| **Random Forest** | **75,7 %** | **63,4 %** | **0,84** |
| Gradient Boosting | 74,1 % | 62,4 % | 0,83 |
| Régression logistique | 70,8 % | 64,5 % | 0,84 |
| Modèle naïf | 0 % | 0 % | 0,50 |

**Décision : Random Forest.** Son recall est équivalent à celui du SVM, et ses prédictions s'expliquent facilement avec SHAP.

### 3. Équilibrage des classes

Le jeu de données contient 65 % de non-diabétiques et 35 % de diabétiques. Quatre méthodes ont été comparées avec Random Forest :

| Méthode | Recall | Précision |
|---|---|---|
| Undersampling | 78,0 % | 62,4 % |
| **class_weight** | **75,7 %** | **63,4 %** |
| SMOTE | 75,3 % | 63,7 % |
| Aucune | 55,4 % | 70,6 % |

**Décision : `class_weight`.** Les trois méthodes d'équilibrage donnent des résultats proches, mais celle-ci ne crée aucune patiente artificielle et ne supprime aucune donnée.

### 4. Choix du seuil de décision

Le seuil est choisi sur le jeu d'entraînement, sans utiliser le jeu de test.

**Décision : seuil de 0,40.** Parmi les seuils testés avec un recall d'au moins 85 %, c'est celui qui a la meilleure précision.

![Choix du seuil](results/threshold_comparison.png)

### 5. Explication des prédictions

SHAP mesure l'effet de chaque variable sur le score. Les variables les plus influentes sont le glucose, l'IMC et l'âge.

Exemple d'une patiente avec un score de 80 sur 100 :

![Explication d'une prédiction](results/shap_patient_example.png)

Ces effets décrivent le fonctionnement du modèle, et non les causes de la maladie.

## Limites

- Le jeu de données est petit : 768 patientes, dont 54 diabétiques dans le jeu de test.
- Il concerne uniquement des femmes d'origine Pima âgées d'au moins 21 ans. Les résultats ne peuvent pas être généralisés à d'autres populations.
- La valeur de l'insuline est absente pour 49 % des patientes.
- Plus de 4 alertes sur 10 sont fausses. Un résultat positif doit être confirmé par une analyse médicale.
- Le score affiché n'est pas une probabilité réelle d'être diabétique.

## Installation

Le projet a été développé avec Python 3.13.

```bash
git clone https://github.com/IHSN1/diabetes-risk-prediction.git
cd diabetes-risk-prediction
python -m venv venv
```

Activer l'environnement virtuel :

```bash
venv\Scripts\activate          # Windows
source venv/bin/activate       # Linux et macOS
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

## Utilisation

| Action | Commande |
|---|---|
| Lancer l'application | `streamlit run app/app.py` |
| Entraîner et évaluer le modèle | `python main.py` |
| Comparer les modèles | `python -m src.compare_models` |
| Comparer les méthodes d'équilibrage | `python -m src.compare_balancing` |
| Choisir le seuil | `python -m src.choose_threshold` |
| Comparer les versions sur le test | `python -m src.final_evaluation` |
| Générer les explications SHAP | `python -m src.explain` |

Pour lancer les tests :

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

## Structure du projet

```
diabetes-risk-prediction/
├── app/
│   └── app.py                  # Application Streamlit
├── data/
│   └── diabetes.csv            # Jeu de données
├── models/
│   └── random_forest.pkl       # Modèle, prétraitement et seuil
├── notebooks/
│   └── exploration.ipynb       # Analyse exploratoire
├── results/                    # Tableaux et graphiques
├── src/
│   ├── preprocessing.py        # Préparation des données
│   ├── compare_models.py       # Comparaison des modèles
│   ├── compare_balancing.py    # Comparaison des méthodes d'équilibrage
│   ├── choose_threshold.py     # Choix du seuil
│   ├── model.py                # Entraînement et sauvegarde
│   ├── evaluate.py             # Métriques et graphiques
│   ├── final_evaluation.py     # Comparaison des versions
│   └── explain.py              # Explications SHAP
├── tests/
│   └── test_project.py         # Tests automatiques
├── main.py                     # Script principal
├── requirements.txt            # Dépendances du projet
└── requirements-dev.txt        # Dépendances de développement
```

## Technologies

Python, pandas, NumPy, scikit-learn, imbalanced-learn, SHAP, Matplotlib, seaborn, Streamlit, pytest.

## Données

[Pima Indians Diabetes Database (Kaggle)](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) : 768 patientes, 8 variables médicales et une variable cible, `Outcome` (0 : non-diabétique, 1 : diabétique).
