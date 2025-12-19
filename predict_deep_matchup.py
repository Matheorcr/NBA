import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# --- CONFIGURATION ---
DATASET_PATH = "nba_complete_dataset.csv"
MODEL_PATH = "nba_deep_model.keras"
SCALER_PATH = "nba_scaler.pkl"

def load_system():
    print("🔌 Connexion à la Boîte Noire (Deep Learning)...")
    try:
        model = load_model(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        df = pd.read_csv(DATASET_PATH)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        print("✅ Système chargé et prêt.")
        return model, scaler, df
    except Exception as e:
        print(f"❌ Erreur de chargement : {e}")
        print("Vérifie que tu as bien lancé 'train_deep_learning.py' avant.")
        exit()

def get_team_stats(df, team_name, game_date):
    # Récupération de l'historique (identique au script précédent)
    team_games = df[(df["home_team"] == team_name) | (df["away_team"] == team_name)].copy()
    team_games = team_games[team_games["date"] < game_date]
    
    if team_games.empty:
        raise ValueError(f"Pas de données pour {team_name}")
        
    last_game = team_games.iloc[-1]
    
    if last_game["home_team"] == team_name:
        return {
            "elo": last_game["home_elo"], "streak": last_game["home_streak"],
            "l5_pts": last_game["home_last5_pts"], "l5_allowed": last_game["home_last5_allowed"],
            "last_date": last_game["date"]
        }
    else:
        return {
            "elo": last_game["away_elo"], "streak": last_game["away_streak"],
            "l5_pts": last_game["away_last5_pts"], "l5_allowed": last_game["away_last5_allowed"],
            "last_date": last_game["date"]
        }

def predict_matchup(model, scaler, df):
    print("\n🧠 --- ORACLE NBA (Réseau de Neurones) ---")
    home_team = input("Domicile : ").strip()
    away_team = input("Extérieur: ").strip()
    
    try:
        # Simulation pour demain
        game_date = pd.to_datetime("2025-02-01") 
        
        # 1. Stats
        s_home = get_team_stats(df, home_team, game_date)
        s_away = get_team_stats(df, away_team, game_date)
        
        # 2. Contexte
        h_rest = (game_date - s_home["last_date"]).days
        a_rest = (game_date - s_away["last_date"]).days
        
        print("\n🚑 Info Stars")
        h_miss = 1 if input(f"Star {home_team} absente ? (o/N) : ").lower() == 'o' else 0
        a_miss = 1 if input(f"Star {away_team} absente ? (o/N) : ").lower() == 'o' else 0

        # 3. Création de la donnée brute
        raw_data = pd.DataFrame([{
            "home_rest": min(h_rest, 7), "away_rest": min(a_rest, 7),
            "home_is_b2b": int(h_rest <= 1), "away_is_b2b": int(a_rest <= 1),
            "home_streak": s_home["streak"], "away_streak": s_away["streak"],
            "elo_diff": s_home["elo"] - s_away["elo"],
            "home_last5_pts": s_home["l5_pts"], "home_last5_allowed": s_home["l5_allowed"],
            "away_last5_pts": s_away["l5_pts"], "away_last5_allowed": s_away["l5_allowed"],
            "home_star_missing": h_miss, "away_star_missing": a_miss
        }])
        
        # 4. NORMALISATION (Crucial pour le Deep Learning !)
        # On utilise le même scaler que lors de l'entraînement
        scaled_data = scaler.transform(raw_data)
        
        # 5. Prédiction
        # Le modèle sort un chiffre entre 0 et 1 (Probabilité Victoire Domicile)
        prob_home_win = model.predict(scaled_data, verbose=0)[0][0]
        
        # 6. Affichage "Bookmaker"
        print("\n" + "="*45)
        print(f"⚡ {home_team} vs {away_team}")
        print("-" * 45)
        
        if prob_home_win > 0.5:
            winner = home_team
            prob = prob_home_win
            cote_min = 1 / prob # Cote minimale pour être rentable
        else:
            winner = away_team
            prob = 1 - prob_home_win
            cote_min = 1 / prob

        print(f"🏆 Vainqueur Modèle : {winner.upper()}")
        print(f"📊 Probabilité Réelle : {prob:.2%}")
        print(f"💰 Value Bet si Cote > {cote_min:.2f}")
        print("="*45)

    except Exception as e:
        print(f"Erreur : {e}")

if __name__ == "__main__":
    model, scaler, df = load_system()
    while True:
        predict_matchup(model, scaler, df)
        if input("\nEncore ? (Enter=Oui, q=Quitter) : ") == 'q': break