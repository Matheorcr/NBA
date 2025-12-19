import pandas as pd
import time
import random
import os
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from bs4 import BeautifulSoup
from config_stars import get_star_player  # On importe ta configuration historique

# --- CONFIGURATION ---
SOURCE_FILE = "nba_games_selenium.csv"       # Ton fichier de 6000 lignes
WORK_FILE = "nba_games_final_progress.csv"   # Fichier de travail
BASE_URL = "https://www.basketball-reference.com"

def setup_driver():
    opts = Options()
    # Mode tête haute (visible) pour moins se faire détecter
    opts.add_argument("--disable-blink-features=AutomationControlled")
    # Tu peux mettre en headless si tu veux, mais c'est plus risqué pour le 429
    # opts.add_argument("--headless") 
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
    
    # On cherche toutes les lignes (dans toutes les tables)
    rows = soup.find_all("tr")
    for row in rows:
        text = row.get_text()
        # Si on trouve le nom du joueur
        if player_name in text:
            # Si c'est écrit "Did Not Play", "Inactive", "Player Suspended", etc.
            if "Did Not Play" in text or "Inactive" in text or "Not With Team" in text:
                return False
            
            # La preuve qu'il a joué : il y a un temps affiché (ex: "34:12")
            if ":" in text:
                return True
                
    return False # Par défaut, si on ne le trouve pas avec du temps de jeu, il est absent

def main():
    print("🚀 Démarrage de la détection des blessures (Historique 2020-2025)...")
    
    # 1. Chargement intelligent (Reprise ou Nouveau)
    if os.path.exists(WORK_FILE):
        print(f"   🔄 Reprise du fichier de travail : {WORK_FILE}")
        df = pd.read_csv(WORK_FILE)
    else:
        print(f"   ✨ Création du fichier de travail depuis : {SOURCE_FILE}")
        df = pd.read_csv(SOURCE_FILE)
        # On ajoute une colonne pour suivre l'avancement
        if "checked" not in df.columns:
            df["checked"] = 0 

    # On convertit la date pour que config_stars puisse l'utiliser
    df["date_dt"] = pd.to_datetime(df["date"])

    driver = setup_driver()
    
    try:
        # On ne traite que ce qui n'est pas encore fait
        indices_to_process = df[df["checked"] == 0].index
        print(f"   🎯 Il reste {len(indices_to_process)} matchs à vérifier.")
        print("   (Astuce : Tu peux arrêter le script avec CTRL+C, ça sauvegarde !)")

        for count, idx in enumerate(indices_to_process):
            row = df.loc[idx]
            
            # A. Qui sont les stars à chercher pour ce match précis ?
            home_star = get_star_player(row["home_team"], row["date_dt"], row["season"])
            away_star = get_star_player(row["away_team"], row["date_dt"], row["season"])
            
            # Petit affichage de contrôle
            print(f"[{count+1}/{len(indices_to_process)}] {row['date']} | {row['home_team']} ({home_star}) vs {row['away_team']} ({away_star}) ...", end="", flush=True)

            if pd.isna(row["box_link"]):
                df.at[idx, "checked"] = 1
                print(" (Pas de lien)")
                continue

            full_url = BASE_URL + row["box_link"]
            
            # B. Tentative d'accès (avec gestion du Ban)
            success = False
            for attempt in range(3): # 3 essais max
                try:
                    driver.get(full_url)
                    soup = BeautifulSoup(driver.page_source, 'html.parser')
                    
                    if is_ban_page(soup):
                        wait_time = 120 * (attempt + 1) # 2 min, puis 4 min
                        print(f"\n   ⛔ BAN DÉTECTÉ ! Pause café de {wait_time}s...")
                        time.sleep(wait_time)
                        continue # On réessaie
                    
                    success = True
                    break
                except Exception as e:
                    print(f" Erreur driver: {e}")
                    time.sleep(5)
            
            if not success:
                print("\n   ❌ Trop d'erreurs, arrêt de sécurité.")
                break

            # C. Analyse de la page
            h_active = is_player_active(soup, home_star)
            a_active = is_player_active(soup, away_star)
            
            # D. Enregistrement (Si active=True, missing=0. Si active=False, missing=1)
            df.at[idx, "home_star_missing"] = 0 if h_active else 1
            df.at[idx, "away_star_missing"] = 0 if a_active else 1
            df.at[idx, "checked"] = 1
            
            print(f" -> {'H_ABS' if not h_active else 'Ok'} / {'A_ABS' if not a_active else 'Ok'}")

            # E. Sauvegarde intermédiaire (tous les 20 matchs)
            if (count + 1) % 20 == 0:
                # On retire la colonne temporaire date_dt avant de sauvegarder pour rester propre
                save_df = df.drop(columns=["date_dt"])
                save_df.to_csv(WORK_FILE, index=False)
                print(f"   💾 Sauvegarde auto ({count+1} faits).")

            # F. Pause humaine (Anti-Ban)
            # Option "Sécurité Maximum" (C'est plus long, mais ça ne plantera pas)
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