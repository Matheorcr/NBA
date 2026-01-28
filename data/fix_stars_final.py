import pandas as pd
import time
import random
import os
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
from config_stars import get_star_player 

# --- CONFIGURATION ---
PROJECT_ROOT = Path(__file__).parent.parent
SOURCE_FILE = PROJECT_ROOT / "nba_games_selenium.csv"       
WORK_FILE = PROJECT_ROOT / "nba_games_final_progress.csv"   
BASE_URL = "https://www.basketball-reference.com"

def setup_driver():
    opts = Options()
    opts.add_argument("--disable-blink-features=AutomationControlled")
    return webdriver.Chrome(options=opts)

def is_ban_page(soup):
    """Détecte si on est bloqué par le site"""
    text = soup.get_text().lower()
    title = soup.title.string.lower() if soup.title else ""
    if "too many requests" in text or "error 429" in text or "blocked" in title:
        return True
    return False

def is_player_active(soup, player_name):
    """Vérifie si le joueur a joué (Temps de jeu > 0)"""
    if not player_name: return False
    
    rows = soup.find_all("tr")
    for row in rows:
        text = row.get_text()
        if player_name in text:
            if "Did Not Play" in text or "Inactive" in text or "Not With Team" in text:
                return False

            if ":" in text:
                return True
                
    return False

def main():
    print("🚀 Démarrage de la détection des blessures (Historique 2020-2025)...")
    
    if os.path.exists(WORK_FILE):
        print(f"   🔄 Reprise du fichier de travail : {WORK_FILE}")
        df = pd.read_csv(WORK_FILE)
    else:
        print(f"   ✨ Création du fichier de travail depuis : {SOURCE_FILE}")
        df = pd.read_csv(SOURCE_FILE)
        if "checked" not in df.columns:
            df["checked"] = 0 

    df["date_dt"] = pd.to_datetime(df["date"])

    driver = setup_driver()
    
    try:
        indices_to_process = df[df["checked"] == 0].index
        print(f"   🎯 Il reste {len(indices_to_process)} matchs à vérifier.")
        print("   (Astuce : Tu peux arrêter le script avec CTRL+C, ça sauvegarde !)")

        for count, idx in enumerate(indices_to_process):
            row = df.loc[idx]
            home_star = get_star_player(row["home_team"], row["date_dt"], row["season"])
            away_star = get_star_player(row["away_team"], row["date_dt"], row["season"])
            
            print(f"[{count+1}/{len(indices_to_process)}] {row['date']} | {row['home_team']} ({home_star}) vs {row['away_team']} ({away_star}) ...", end="", flush=True)

            if pd.isna(row["box_link"]):
                df.at[idx, "checked"] = 1
                print(" (Pas de lien)")
                continue

            full_url = BASE_URL + row["box_link"]
            
            success = False
            for attempt in range(3): 
                try:
                    driver.get(full_url)
                    soup = BeautifulSoup(driver.page_source, 'html.parser')
                    
                    if is_ban_page(soup):
                        wait_time = 120 * (attempt + 1) 
                        print(f"\n   ⛔ BAN DÉTECTÉ ! Pause café de {wait_time}s...")
                        time.sleep(wait_time)
                        continue 
                    
                    success = True
                    break
                except Exception as e:
                    print(f" Erreur driver: {e}")
                    time.sleep(5)
            
            if not success:
                print("\n   ❌ Trop d'erreurs, arrêt de sécurité.")
                break

            h_active = is_player_active(soup, home_star)
            a_active = is_player_active(soup, away_star)
            df.at[idx, "home_star_missing"] = 0 if h_active else 1
            df.at[idx, "away_star_missing"] = 0 if a_active else 1
            df.at[idx, "checked"] = 1
            print(f" -> {'H_ABS' if not h_active else 'Ok'} / {'A_ABS' if not a_active else 'Ok'}")

            if (count + 1) % 20 == 0:
                save_df = df.drop(columns=["date_dt"])
                save_df.to_csv(WORK_FILE, index=False)
                print(f"   💾 Sauvegarde auto ({count+1} faits).")
            time.sleep(random.uniform(3.0, 5.0))

    except KeyboardInterrupt:
        print("\n   🛑 Arrêt demandé par l'utilisateur.")
    except Exception as e:
        print(f"\n   ❌ Erreur critique : {e}")
    finally:
        driver.quit()
        if "date_dt" in df.columns:
            df = df.drop(columns=["date_dt"])
        df.to_csv(WORK_FILE, index=False)
        print(f"\n✅ Progression sauvegardée dans {WORK_FILE}")

if __name__ == "__main__":
    main()