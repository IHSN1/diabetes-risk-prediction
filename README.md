# 🩺 Prédiction du Diabète — Projet Data Mining

> Projet réalisé dans le cadre du cours de Data Mining  
> Algorithme : **Random Forest** | Dataset : **Pima Indians Diabetes**

---

## 👥 Membres du groupe

| Nom | Prénom |
|-----|--------|
| Laaouine | Aya |
| Moulabbi | Ihssane |
| Boutaskiouin | Kawtar |

---

## 🎯 Objectif

Prédire si un patient est **diabétique ou non** à partir de données médicales, en utilisant un modèle de classification binaire basé sur le **Random Forest**.

---

## 📁 Structure du projet

```
Dabete/
│
├── data/
│   └── diabetes.csv              # Dataset Pima Indians
│
├── src/
│   ├── preprocessing.py          # Nettoyage & normalisation
│   ├── model.py                  # Entraînement & sauvegarde
│   └── evaluate.py               # Métriques & visualisations
│
├── app/
│   └── app.py                    # Interface Streamlit
│
├── notebooks/
│   └── exploration.ipynb         # Analyse exploratoire (EDA)
│
├── models/
│   └── random_forest.pkl         # Modèle sauvegardé
│
├── main.py                       # Script principal
└── requirements.txt
```

---

## 🔄 Processus Data Mining suivi

1. **Compréhension du problème** — Classification binaire : diabétique / non-diabétique
2. **Collecte des données** — Dataset Pima Indians (Kaggle, 768 patients, 8 variables)
3. **Prétraitement** — Remplacement des valeurs nulles par la médiane, normalisation StandardScaler
4. **Exploration & visualisation** — Statistiques descriptives, distributions, corrélations
5. **Modélisation** — Random Forest (100 arbres, max_depth=6)
6. **Évaluation** — Accuracy : 74% | F1-Score : 0.81 (non-diabétique) / 0.58 (diabétique)
7. **Déploiement** — Interface utilisateur avec Streamlit ⭐

---

## 📊 Résultats

| Métrique | Valeur |
|----------|--------|
| Accuracy | **74%** |
| F1-Score (Non-diabétique) | **0.81** |
| F1-Score (Diabétique) | **0.58** |
| ROC-AUC | ~0.80 |

---

## ⚙️ Installation & Utilisation

### 1. Cloner le repo
```bash
git clone https://github.com/Aya-Lae/Diabete-DataMining.git
cd Diabete-DataMining
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Lancer le projet principal
```bash
python main.py
```

### 4. Lancer l'interface Streamlit
```bash
streamlit run app/app.py
```

---

## 🛠️ Technologies utilisées

- **Python 3**
- **Pandas / NumPy** — Manipulation des données
- **Scikit-learn** — Modélisation (Random Forest)
- **Matplotlib / Seaborn** — Visualisation
- **Streamlit** — Déploiement de l'interface
- **Joblib** — Sauvegarde du modèle

---

## 📂 Dataset

- **Source** : [Pima Indians Diabetes Database — Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **Taille** : 768 patients, 8 variables médicales
- **Cible** : `Outcome` (0 = Non-diabétique, 1 = Diabétique)
