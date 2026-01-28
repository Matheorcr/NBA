import pandas as pd
import numpy as np
from collections import defaultdict, deque
from pathlib import Path

# --- CONFIGURATION ---
# Chemins relatifs au répertoire du projet (racine)
PROJECT_ROOT = Path(__file__).parent.parent
INPUT_PATH = PROJECT_ROOT / "nba_games_final_progress.csv"
OUTPUT_PATH = PROJECT_ROOT / "nba_complete_dataset.csv"

def calculate_elo(rating_a, rating_b, score_a, score_b, k_factor=20):
    """Calcule le nouveau score Elo après un match."""
    expected_a = 1 / (1 + 10 ** ((rating_b - rating_a) / 400))
    actual_a = 1 if score_a > score_b else 0
    return rating_a + k_factor * (actual_a - expected_a)

def build_features(df):
    print("🚀 Transformation des données (Elo, Rest, Streaks)...")
    
    # 1. Préparation
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["home_win"] = (df["home_pts"] > df["away_pts"]).astype(int)

    # 2. Initialisation des historiques
    # On garde l'état en mémoire d'une saison à l'autre (l'Elo se conserve !)
    team_stats = defaultdict(lambda: {
        "games_played": 0,
        "wins": 0,
        "last_game_date": None,
        "streak": 0,
        "elo": 1500, # Chaque équipe commence à 1500 en 2020
        "recent_pts_scored": deque(maxlen=5),
        "recent_pts_allowed": deque(maxlen=5)
    })

    features_list = []

    # 3. Boucle Temporelle (2020 -> 2025)
    total = len(df)
    for idx, row in df.iterrows():
        if idx % 1000 == 0: print(f"   Traitement match {idx}/{total}...", end="\r")

        home = row["home_team"]
        away = row["away_team"]
        date = row["date"]
        
        stats_home = team_stats[home]
        stats_away = team_stats[away]

        # Calcul du repos (jours)
        def get_days_rest(last_date):
            if last_date is None: return 7 # Repos max si premier match
            delta = (date - last_date).days
            return delta if delta > 0 else 7 # Sécurité si données bizarres

        home_rest = get_days_rest(stats_home["last_game_date"])
        away_rest = get_days_rest(stats_away["last_game_date"])

        # Moyennes glissantes
        def get_avg(d, default=110):
            return sum(d) / len(d) if d else default

        # --- CONSTRUCTION DE LA LIGNE ---
        features = {
            "date": date,
            "home_team": home,
            "away_team": away,
            "season": row["season"],
            
            # Contextuel
            "home_rest": min(home_rest, 7),
            "away_rest": min(away_rest, 7),
            "home_is_b2b": int(home_rest <= 1),
            "away_is_b2b": int(away_rest <= 1),
            
            # Forme
            "home_streak": stats_home["streak"],
            "away_streak": stats_away["streak"],
            "home_elo": stats_home["elo"],
            "away_elo": stats_away["elo"],
            "elo_diff": stats_home["elo"] - stats_away["elo"],
            
            # Stats Récents (5 derniers matchs)
            "home_last5_pts": get_avg(stats_home["recent_pts_scored"]),
            "home_last5_allowed": get_avg(stats_home["recent_pts_allowed"]),
            "away_last5_pts": get_avg(stats_away["recent_pts_scored"]),
            "away_last5_allowed": get_avg(stats_away["recent_pts_allowed"]),
            
            # Effectif (Ta feature clé !)
            "home_star_missing": row["home_star_missing"],
            "away_star_missing": row["away_star_missing"],
            
            # CIBLE
            "target_home_win": row["home_win"]
        }
        features_list.append(features)

        # --- MISE A JOUR POST-MATCH ---
        stats_home["games_played"] += 1
        stats_away["games_played"] += 1
        stats_home["last_game_date"] = date
        stats_away["last_game_date"] = date
        
        stats_home["recent_pts_scored"].append(row["home_pts"])
        stats_home["recent_pts_allowed"].append(row["away_pts"])
        stats_away["recent_pts_scored"].append(row["away_pts"])
        stats_away["recent_pts_allowed"].append(row["home_pts"])
        
        if row["home_win"]:
            stats_home["wins"] += 1
            stats_home["streak"] = stats_home["streak"] + 1 if stats_home["streak"] > 0 else 1
            stats_away["streak"] = stats_away["streak"] - 1 if stats_away["streak"] < 0 else -1
            # Elo Update
            new_home_elo = calculate_elo(stats_home["elo"], stats_away["elo"], 1, 0)
            new_away_elo = calculate_elo(stats_away["elo"], stats_home["elo"], 0, 1)
        else:
            stats_away["wins"] += 1
            stats_away["streak"] = stats_away["streak"] + 1 if stats_away["streak"] > 0 else 1
            stats_home["streak"] = stats_home["streak"] - 1 if stats_home["streak"] < 0 else -1
            # Elo Update
            new_home_elo = calculate_elo(stats_home["elo"], stats_away["elo"], 0, 1)
            new_away_elo = calculate_elo(stats_away["elo"], stats_home["elo"], 1, 0)
            
        stats_home["elo"] = new_home_elo
        stats_away["elo"] = new_away_elo

    return pd.DataFrame(features_list)

if __name__ == "__main__":
    try:
        df_raw = pd.read_csv(INPUT_PATH)
        df_final = build_features(df_raw)
        
        df_final.to_csv(OUTPUT_PATH, index=False)
        print(f"\n✅ Terminé ! Fichier final : {OUTPUT_PATH}")
        print(f"Dimensions : {df_final.shape}")
        
    except Exception as e:
        print(f"Erreur : {e}")