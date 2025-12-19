import pandas as pd
import time
import random
import os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup

# --- CONFIGURATION ---
SOURCE_FILE = "nba_games_selenium.csv"    # Ton fichier original propre (avec des 0)
WORK_FILE = "nba_games_progress.csv"      # Fichier de sauvegarde temporaire
BASE_URL = "https://www.basketball-reference.com"

# Liste des Stars (Identique à précédemment)
STAR_PLAYERS = {
    "Atlanta Hawks": "Trae Young", "Boston Celtics": "Jayson Tatum",
    "Brooklyn Nets": "Mikal Bridges", "Charlotte Hornets": "LaMelo Ball",
    "Chicago Bulls": "DeMar DeRozan", "Cleveland Cavaliers": "Donovan Mitchell",
    "Dallas Mavericks": "Luka Dončić", "Denver Nuggets": "Nikola Jokić",
    "Detroit Pistons": "Cade Cunningham", "Golden State Warriors": "Stephen Curry",
    "Houston Rockets": "Alperen Şengün", "Indiana Pacers": "Tyrese Haliburton",
    "Los Angeles Clippers": "Kawhi Leonard", "Los Angeles Lakers": "LeBron James",
    "Memphis Grizzlies": "Ja Morant", "Miami Heat": "Jimmy Butler",
    "Milwaukee Bucks": "Giannis Antetokounmpo", "Minnesota Timberwolves": "Anthony Edwards",
    "New Orleans Pelicans": "Zion Williamson", "New York Knicks": "Jalen Brunson",
    "Oklahoma City Thunder": "Shai Gilgeous-Alexander", "Orlando Magic": "Paolo Banchero",
    "Philadelphia 76ers": "Joel Embiid", "Phoenix Suns": "Devin Booker",
    "Portland Trail Blazers": "Anfernee Simons", "Sacramento Kings": "De'Aaron Fox",
    "San Antonio Spurs": "Victor Wembanyama", "Toronto Raptors": "Scottie Barnes",
    "Utah Jazz": "Lauri Markkanen", "Washington Wizards": "Kyle Kuzma"
}

def setup_driver():
    opts = Options()
    opts.add_argument("--disable-blink-features=AutomationControlled")
    # opts.add_argument("--headless") # Garde-le commenté pour voir si une page 'Blocked' apparaît
    return webdriver.Chrome(options=opts)

def is_ban_page(soup):
    text = soup.get_text().lower()
    title = soup.title.string.lower() if soup.title else ""
    if "too many requests" in text or "error 429" in text or "blocked" in title:
        return True
    return False

def is_player_active(soup, player_name):
    if not player_name: return False
    rows = soup.find_all("tr")
    for row in rows:
        text = row.get_text()
        if player_name in text:
            if "Did Not Play" in text or "Inactive" in text: return False
            if ":" in text: return True
    return False

def main():
    print("🚀 Démarrage du script de correction robuste...")
    
    # 1. Chargement intelligent (Reprise ou Nouveau)
    if os.path.exists(WORK_FILE):
        print(f"   🔄 Reprise du fichier existant : {WORK_FILE}")
        df = pd.read_csv(WORK_FILE)
    else:
        print(f"   ✨ Création du fichier de travail depuis : {SOURCE_FILE}")
        df = pd.read_csv(SOURCE_FILE)
        # On ajoute une colonne pour savoir si la ligne a été vérifiée
        if "checked" not in df.columns:
            df["checked"] = 0 

    driver = setup_driver()
    total_rows = len(df)
    
    try:
        # On ne traite que les lignes qui n'ont pas encore été checkées (checked == 0)
        indices_to_process = df[df["checked"] == 0].index
        print(f"   🎯 Reste à traiter : {len(indices_to_process)} matchs.")

        for count, idx in enumerate(indices_to_process):
            row = df.loc[idx]
            box_link = row.get("box_link")
            
            # Affichage de progression
            print(f"[{count+1}/{len(indices_to_process)}] Match {idx}: {row['home_team']} vs {row['away_team']}...", end="", flush=True)
            
            if pd.isna(box_link):
                df.at[idx, "checked"] = 1 # Pas de lien, on marque comme fait
                print(" (Pas de lien)")
                continue

            full_url = BASE_URL + box_link
            
            # --- BOUCLE DE RETRY EN CAS DE BAN ---
            max_retries = 3
            success = False
            
            for attempt in range(max_retries):
                driver.get(full_url)
                soup = BeautifulSoup(driver.page_source, 'html.parser')
                
                if is_ban_page(soup):
                    wait_time = 120 * (attempt + 1) # 2 min, puis 4 min...
                    print(f"\n   ⛔ BAN DÉTECTÉ ! Pause de {wait_time}s...")
                    time.sleep(wait_time)
                    continue # On réessaie
                else:
                    success = True
                    break
            
            if not success:
                print("\n   ❌ IMPOSSIBLE DE PASSER LE BAN. Arrêt de sécurité.")
                break # On sort de la boucle principale pour sauvegarder

            # --- ANALYSE ---
            home_star = STAR_PLAYERS.get(row["home_team"])
            away_star = STAR_PLAYERS.get(row["away_team"])
            
            home_active = is_player_active(soup, home_star)
            away_active = is_player_active(soup, away_star)
            
            # Mise à jour
            df.at[idx, "home_star_missing"] = 0 if home_active else 1
            df.at[idx, "away_star_missing"] = 0 if away_active else 1
            df.at[idx, "checked"] = 1 # Marqué comme fait !
            
            print(f" OK (Home miss: {not home_active}, Away miss: {not away_active})")

            # --- SAUVEGARDE RÉGULIÈRE ---
            if (count + 1) % 20 == 0:
                df.to_csv(WORK_FILE, index=False)
                print(f"   💾 Progression sauvegardée ({count+1} faits).")

            # --- PAUSE ANTI-BAN ---
            time.sleep(random.uniform(3.5, 6.0)) # Pause aléatoire cruciale

    except KeyboardInterrupt:
        print("\n   🛑 Interruption utilisateur. Sauvegarde en cours...")
    except Exception as e:
        print(f"\n   ❌ Erreur inattendue : {e}")
    finally:
        driver.quit()
        df.to_csv(WORK_FILE, index=False)
        print(f"\n✅ Terminé pour cette session. Fichier mis à jour : {WORK_FILE}")
        print(f"   Matchs restants : {len(df[df['checked'] == 0])}")

if __name__ == "__main__":
    main()