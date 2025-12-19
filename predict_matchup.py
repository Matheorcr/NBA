import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier

# --- CONFIGURATION ---
DATASET_PATH = "nba_complete_dataset.csv"

def load_and_train():
    print("⏳ Chargement des données et entraînement du modèle...")
    df = pd.read_csv(DATASET_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    
    # On entraîne sur TOUT l'historique pour avoir le modèle le plus intelligent possible à l'instant T
    features = [
        "home_rest", "away_rest", "home_is_b2b", "away_is_b2b",
        "home_streak", "away_streak", 
        "elo_diff", "home_last5_pts", "home_last5_allowed",
        "away_last5_pts", "away_last5_allowed",
        "home_star_missing", "away_star_missing"
    ]
    target = "target_home_win"
    
    X = df[features]
    y = df[target]
    
    model = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42)
    model.fit(X, y)
    
    return model, df

def get_team_stats(df, team_name, game_date):
    # On cherche le dernier match joué par cette équipe AVANT la date du match
    team_games = df[(df["home_team"] == team_name) | (df["away_team"] == team_name)].copy()
    team_games = team_games[team_games["date"] < game_date]
    
    if team_games.empty:
        raise ValueError(f"Aucune donnée historique trouvée pour {team_name}")
        
    last_game = team_games.iloc[-1]
    
    # Récupération des stats au sortir du dernier match
    if last_game["home_team"] == team_name:
        elo = last_game["home_elo"] # Note: C'est l'Elo AVANT le dernier match, mais on fera avec pour la démo
        streak = last_game["home_streak"]
        l5_pts = last_game["home_last5_pts"]
        l5_allowed = last_game["home_last5_allowed"]
    else:
        elo = last_game["away_elo"]
        streak = last_game["away_streak"]
        l5_pts = last_game["away_last5_pts"]
        l5_allowed = last_game["away_last5_allowed"]
        
    last_date = last_game["date"]
    
    return {
        "elo": elo,
        "streak": streak,
        "l5_pts": l5_pts,
        "l5_allowed": l5_allowed,
        "last_date": last_date
    }

def predict_game(model, df):
    print("\n🏀 --- PRÉDICTEUR NBA --- 🏀")
    print("Entrez les équipes exactement comme dans le fichier (ex: Los Angeles Lakers)")
    
    home_team = input("Équipe Domicile : ").strip()
    away_team = input("Équipe Extérieur: ").strip()
    
    try:
        # Simulation pour "Demain" (ou une date proche de la fin de ton dataset)
        # Comme ton dataset s'arrête fin Janvier 2025, disons qu'on prédit pour le 1er Février
        game_date = pd.to_datetime("2025-02-01") 
        
        # 1. Récupération des stats historiques
        stats_home = get_team_stats(df, home_team, game_date)
        stats_away = get_team_stats(df, away_team, game_date)
        
        # 2. Calcul du contexte (Repos)
        home_rest = (game_date - stats_home["last_date"]).days
        away_rest = (game_date - stats_away["last_date"]).days
        
        # 3. Demande interactive pour les stars (Le gros plus !)
        print("\n🚑 Info Blessure (Source : ESPN/Twitter)")
        h_star_in = input(f"La star de {home_team} est-elle absente ? (o/N) : ").lower() == 'o'
        a_star_in = input(f"La star de {away_team} est-elle absente ? (o/N) : ").lower() == 'o'

        # 4. Construction de la ligne de données
        features_data = pd.DataFrame([{
            "home_rest": min(home_rest, 7),
            "away_rest": min(away_rest, 7),
            "home_is_b2b": int(home_rest <= 1),
            "away_is_b2b": int(away_rest <= 1),
            "home_streak": stats_home["streak"],
            "away_streak": stats_away["streak"],
            "elo_diff": stats_home["elo"] - stats_away["elo"],
            "home_last5_pts": stats_home["l5_pts"],
            "home_last5_allowed": stats_home["l5_allowed"],
            "away_last5_pts": stats_away["l5_pts"],
            "away_last5_allowed": stats_away["l5_allowed"],
            "home_star_missing": int(h_star_in),
            "away_star_missing": int(a_star_in)
        }])
        
        # 5. Prédiction
        proba = model.predict_proba(features_data)[0] # [Proba Defaite, Proba Victoire]
        win_prob = proba[1]
        
        print("\n" + "="*40)
        print(f"⚔️  DUEL : {home_team} vs {away_team}")
        print(f"📊 Elo Diff : {stats_home['elo']:.0f} vs {stats_away['elo']:.0f} (Avantage: {stats_home['elo'] - stats_away['elo']:.0f})")
        print("-" * 40)
        
        if win_prob > 0.5:
            confiance = "Faible" if win_prob < 0.55 else "Forte" if win_prob > 0.65 else "Moyenne"
            print(f"🏆 VAINQUEUR PRÉDIT : {home_team.upper()}")
            print(f"📈 Probabilité : {win_prob:.1%}")
            print(f"🔒 Confiance : {confiance}")
        else:
            confiance = "Faible" if win_prob > 0.45 else "Forte" if win_prob < 0.35 else "Moyenne"
            print(f"🏆 VAINQUEUR PRÉDIT : {away_team.upper()}")
            print(f"📈 Probabilité : {1-win_prob:.1%} (pour l'extérieur)")
            print(f"🔒 Confiance : {confiance}")
        print("="*40)

    except Exception as e:
        print(f"\n❌ Erreur : {e}")
        print("Vérifie l'orthographe des équipes (ex: 'Boston Celtics', pas 'Celtics')")

if __name__ == "__main__":
    model, df = load_and_train()
    while True:
        predict_game(model, df)
        if input("\nAutre prono ? (Enter=Oui, q=Quitter) : ") == 'q':
            break