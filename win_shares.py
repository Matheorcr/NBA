import pandas as pd
import time
from io import StringIO
from selenium import webdriver
from selenium.webdriver.chrome.options import Options

# --- CONFIGURATION ---
SEASONS = [2020, 2021, 2022, 2023, 2024] # De 2019-2020 à 2023-2024

# Codes des équipes
TEAM_MAPPING = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BRK": "Brooklyn Nets", "CHI": "Chicago Bulls",
    "CHO": "Charlotte Hornets", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHO": "Phoenix Suns",
    "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz", "WAS": "Washington Wizards"
}

def setup_driver():
    opts = Options()
    # opts.add_argument("--headless") # Garde visible pour surveiller
    opts.add_argument("--disable-blink-features=AutomationControlled")
    return webdriver.Chrome(options=opts)

def get_top_ws_player(driver, team_code, season):
    url = f"https://www.basketball-reference.com/teams/{team_code}/{season}.html"
    try:
        driver.get(url)
        # Petite pause pour laisser le temps au JS de s'exécuter si besoin
        # time.sleep(0.5) 
        
        # ASTUCE DE SENIOR DEV :
        # On récupère le code source et on retire les commentaires HTML.
        # Cela force pandas à voir les tables cachées dans html = driver.page_source.replace("", "")
        
        # On utilise StringIO pour éviter le FutureWarning
        dfs = pd.read_html(StringIO(html))
        
        target_df = None
        # On cherche la table qui contient "WS" (Win Shares)
        for df in dfs:
            if "WS" in df.columns and "Player" in df.columns:
                # Vérification supplémentaire pour éviter les fausses tables
                if len(df) > 5: 
                    target_df = df
                    break
        
        if target_df is None:
            return "Unknown"

        # Nettoyage
        # On vire les lignes de séparation qui répètent les headers
        target_df = target_df[target_df["Player"] != "Player"]
        
        # Conversion en numérique
        target_df["WS"] = pd.to_numeric(target_df["WS"], errors='coerce')
        
        # Tri descendant
        top_player = target_df.sort_values("WS", ascending=False).iloc[0]["Player"]
        
        # Nettoyage du nom (retirer les (C) ou étoiles)
        top_player = top_player.split(" (")[0].strip() # Retire "(C)"
        
        return top_player

    except Exception as e:
        print(f"  ❌ Erreur pour {team_code} {season}: {e}")
        return None

def main():
    print("🤖 Génération du Dictionnaire via Selenium...")
    driver = setup_driver()
    star_history = {}

    try:
        for season in SEASONS:
            print(f"\n📅 Saison {season}...")
            season_dict = {}
            
            for code, full_name in TEAM_MAPPING.items():
                player = get_top_ws_player(driver, code, season)
                if player:
                    season_dict[full_name] = player
                    print(f"  - {full_name}: {player}")
                
                # Pause courte pour ne pas brusquer le serveur
                # time.sleep(0.5)
                
            star_history[season] = season_dict
            
    finally:
        driver.quit()

    print("\n\n✅ CODE À COPIER DANS TON PROJET :")
    print("-" * 50)
    print(f"STAR_HISTORY = {star_history}")
    print("-" * 50)

if __name__ == "__main__":
    main()