# 🏀 NBA Game Prediction System

Système de prédiction des résultats de matchs NBA utilisant le Machine Learning et l'analyse de données historiques.

## 📋 Description

Ce projet utilise des algorithmes de Machine Learning pour prédire l'issue des matchs NBA en se basant sur plusieurs facteurs :
- Système de classement Elo
- Statistiques récentes des équipes (5 derniers matchs)
- État de forme (séries de victoires/défaites)
- Repos entre les matchs (back-to-back)
- Absence de joueurs stars

L'application propose une interface web interactive développée avec Streamlit pour visualiser les prédictions en temps réel.


##  Installation

### Prérequis

- Python 3.12+
- pip
- virtualenv (recommandé)

### Configuration

1. Cloner le repository
```bash
git clone <your-repo-url>
cd projet
```

2. Créer et activer l'environnement virtuel
```bash
python -m venv .venv
source .venv/bin/activate  # Sur macOS/Linux
# ou
.venv\Scripts\activate  # Sur Windows
```

3. Installer les dépendances
```bash
pip install -r requirements.txt
```

## 📁 Structure du Projet

```
projet/
├── main.py                          # Point d'entrée principal (menu interactif)
├── app_nba.py                       # Application Streamlit
│
├── data/                            # Pipeline de données
│   ├── generate_dataset.py          # Génération du dataset complet
│   ├── data_features.py             # Extraction des features
│   ├── fix_stars_final.py           # Gestion des joueurs stars manquants
│   └── config_stars.py              # Configuration des stars NBA
│
├── models/                          # Modèles et entraînement
│   ├── train_models.py              # Script consolidé d'entraînement
│   ├── compare_model_errors.py      # Analyse comparative des erreurs
│   └── old_scripts/                 # Archive des versions antérieures
│
├── logos/                           # Ressources graphiques
├── nba_complete_dataset.csv         # Dataset final pour le ML
└── nba_games_final_progress.csv     # Données historiques sources
```

## Utilisation

### Menu Principal

Lancer le menu interactif :
```bash
python main.py
```

Le menu propose les options suivantes :

**1. Gestion des données**
- Générer/mettre à jour le dataset
- Ajouter les features

**2. Entraînement des modèles**
- Random Forest
- XGBoost
- Régression Linéaire
- Tous les modèles

**3. Analyse**
- Comparer les erreurs entre modèles

**4. Application**
- Lancer l'interface Streamlit

### Application Streamlit

Démarrer l'application web :
```bash
streamlit run app_nba.py
# ou via le menu : option 5
```

L'application sera accessible à l'adresse : `http://localhost:8501`

**Fonctionnalités de l'application** :
- **Sélection de modèles** : Menu déroulant pour choisir le modèle de prédiction (XGBoost, Random Forest, ou Régression Linéaire). Le scaler est automatiquement chargé pour la régression linéaire.
- **Cases à cocher "Star absente"** : Permet d'indiquer si un joueur star est absent pour chaque équipe, ce qui influence la prédiction.
- **Cote minimale** : La "Cote min" affichée représente la cote équitable calculée à partir de la probabilité prédite (1/probabilité). C'est la cote théorique juste selon le modèle. Pour qu'un pari soit intéressant, la cote proposée par le bookmaker devrait être supérieure à cette valeur.
- **Historique et statistiques** : Affiche les résultats précédents des confrontations directes (Head-to-Head) et la forme récente des équipes sélectionnées (10 derniers matchs).

## 📊 Features Utilisées

| Feature | Description |
|---------|-------------|
| `elo_diff` | Différence de rating Elo entre les équipes |
| `home_last5_pts` | Points moyens sur les 5 derniers matchs (domicile) |
| `away_last5_pts` | Points moyens sur les 5 derniers matchs (extérieur) |
| `home_last5_allowed` | Points encaissés sur les 5 derniers matchs (domicile) |
| `away_last5_allowed` | Points encaissés sur les 5 derniers matchs (extérieur) |
| `home_streak` | Série de victoires/défaites (domicile) |
| `away_streak` | Série de victoires/défaites (extérieur) |
| `home_rest` | Jours de repos depuis le dernier match (domicile) |
| `away_rest` | Jours de repos depuis le dernier match (extérieur) |
| `home_is_b2b` | Match joué en back-to-back (domicile) |
| `away_is_b2b` | Match joué en back-to-back (extérieur) |
| `home_star_missing` | Joueur star absent (domicile) |
| `away_star_missing` | Joueur star absent (extérieur) |

## Modèles de Machine Learning

### Résultats globaux 

| Métrique | Random Forest | XGBoost | Régression Linéaire |
|----------|---------------|---------|-------------------|
| Accuracy | 65.61% | 65.16% | 66.12% |
| ROC-AUC | 0.7063 | 0.7051 | 0.7110 |
| Log Loss | 0.6228 | 0.6213 | 0.6665 |
| Brier Score | 0.2165 | 0.2161 | 0.2196 |
| R² | 0.1251 | 0.1265 | 0.1108 |
| Surapprentissage | 3.45% | 2.43% | -1.06% |

**Baseline** (classe majoritaire) : 55.07%  
**Gain moyen** : +10 à +11 points de précision  
**Test set** : 1,963 matchs (saison 2025)  
**Train set** : 6,235 matchs (saisons 2020-2024)

### Observations

- **Surapprentissage contrôlé** : RF 3.45%, XGBoost 2.43% (léger et normal)
- **Très bonne généralisation** : Régression Linéaire (gap -1.06%)
- **Performance stable** : Validation croisée 5-fold
- **R² bas** : Normal en classification binaire, métriques pertinentes : Accuracy, ROC-AUC, Log Loss
- **Modèle préconisé** : Résultats similaires pour tous, maisXGBoost pour son équilibre dans l'importance des features.


## 📈 Améliorations Futures

- [ ] Intégration de données en temps réel via API NBA
- [ ] Ajout de features avancées (injuries, matchups historiques)
- [ ] Système de paris sportifs simulés


## 👤 Auteurs

**Matheo Richer**  
**Ludovic Courtin**

M2 - Projet de Machine Learning  
Janvier 2026
