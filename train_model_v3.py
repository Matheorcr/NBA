import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --- CONFIGURATION ---
INPUT_FILE = "nba_complete_dataset.csv"

def train_final_model():
    print("🧠 Chargement du dataset complet...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"❌ Erreur : Fichier {INPUT_FILE} introuvable. Lance generate_dataset.py d'abord !")
        return

    # Tri temporel strict
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    # Features
    features = [
        "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
        "home_streak", "away_streak", 
        "elo_diff", "home_last5_pts", "home_last5_allowed",
        "away_last5_pts", "away_last5_allowed",
        "home_star_missing", "away_star_missing"
    ]
    target = "target_home_win"

    # --- STRATÉGIE DE TEST ---
    # On garde la dernière saison complète (2024) et 2025 pour le test
    # Entraînement : 2020, 2021, 2022, 2023
    # Test : 2024, 2025
    
    # Masque pour séparer
    train_mask = df["season"] < 2024
    test_mask = df["season"] >= 2024
    
    X_train = df[train_mask][features]
    y_train = df[train_mask][target]
    
    X_test = df[test_mask][features]
    y_test = df[test_mask][target]
    
    print(f"📉 Train set (2020-2023) : {len(X_train)} matchs")
    print(f"📈 Test set (2024-2025)  : {len(X_test)} matchs")

    # --- ENTRAÎNEMENT ---
    print("\n🌲 Entraînement du Random Forest...")
    # On augmente un peu la profondeur car on a plus de données
    model = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42)
    model.fit(X_train, y_train)
    
    # --- ÉVALUATION ---
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n🏆 ACCURACY FINALE : {acc:.2%}")
    print("-" * 30)
    
    # --- ANALYSE DES ERREURS ---
    cm = confusion_matrix(y_test, y_pred)
    print("Matrice de Confusion :")
    print(cm)
    
    # Feature Importance
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n🔑 Top 5 Facteurs Décisifs :")
    for f in range(5):
        print(f"  {f+1}. {features[indices[f]]} ({importances[indices[f]]:.4f})")

    # --- SAUVEGARDE DU MODÈLE (Optionnel) ---
    # import joblib
    # joblib.dump(model, "nba_model_v1.pkl")
    # print("\n💾 Modèle sauvegardé sous 'nba_model_v1.pkl'")

if __name__ == "__main__":
    train_final_model()