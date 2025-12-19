import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# --- CONFIGURATION ---
INPUT_FILE = "nba_final_dataset.csv"

def train_and_evaluate():
    print("🧠 Chargement du cerveau artificiel...")
    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # 1. Sélection des Features (X) et de la Cible (y)
    # On retire les colonnes texte ou futures
    features = [
        "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
        "home_streak", "away_streak", 
        "elo_diff", # La différence de niveau (Elo Home - Elo Away)
        "home_last5_pts", "home_last5_allowed",
        "away_last5_pts", "away_last5_allowed",
        "home_star_missing", "away_star_missing"
    ]
    target = "target_home_win"

    X = df[features]
    y = df[target]

    print(f"📊 Features utilisées ({len(features)}) : {features}")

    # 2. Séparation Temporelle (Train / Test)
    # On ne prend pas aléatoirement ! On coupe à une date précise.
    # Ex: On s'entraîne sur les 1000 premiers matchs, on teste sur les 200 derniers (fin de saison)
    split_index = int(len(df) * 0.85) 
    
    X_train = X.iloc[:split_index]
    y_train = y.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_test = y.iloc[split_index:]
    
    test_dates = df.iloc[split_index:]["date"]

    print(f"📉 Train set : {len(X_train)} matchs | 📈 Test set : {len(X_test)} matchs")

    # 3. Modèle 1 : Random Forest (Forêt Aléatoire)
    print("\n🌲 Entraînement Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    rf_model.fit(X_train, y_train)
    
    y_pred_rf = rf_model.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    print(f"✅ Random Forest Accuracy : {acc_rf:.2%}")

    # 4. Modèle 2 : XGBoost (Gradient Boosting)
    print("\n🚀 Entraînement XGBoost...")
    xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb_model.fit(X_train, y_train)
    
    y_pred_xgb = xgb_model.predict(X_test)
    acc_xgb = accuracy_score(y_test, y_pred_xgb)
    print(f"✅ XGBoost Accuracy : {acc_xgb:.2%}")

    # 5. Analyse des résultats (Feature Importance)
    # On regarde ce qui a le plus compté pour le Random Forest
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]

    print("\n🔑 Facteurs les plus importants (Top 5) :")
    for f in range(5):
        print(f"  {f+1}. {features[indices[f]]} ({importances[indices[f]]:.4f})")

    # 6. Exemple de Prédictions ratées/réussies
    print("\n🔮 Exemples sur le Test Set :")
    results = pd.DataFrame({
        "Date": test_dates,
        "Home": df.iloc[split_index:]["home_team"],
        "Away": df.iloc[split_index:]["away_team"],
        "Réalité": y_test,
        "Prédiction_RF": y_pred_rf
    })
    # On affiche 5 derniers matchs
    print(results.tail())
    
    # Matrice de confusion simplifiée
    cm = confusion_matrix(y_test, y_pred_rf)
    print("\nMatrice de Confusion (Random Forest):")
    print(f"Vrais Négatifs (Victoire Extérieure bien prédite): {cm[0][0]}")
    print(f"Faux Positifs (Cru Victoire Domicile mais perdu): {cm[0][1]}")
    print(f"Faux Négatifs (Cru Défaite Domicile mais gagné): {cm[1][0]}")
    print(f"Vrais Positifs (Victoire Domicile bien prédite): {cm[1][1]}")

if __name__ == "__main__":
    train_and_evaluate()