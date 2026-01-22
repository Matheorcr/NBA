import time
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import random

# --- CONFIGURATION ---

# SCRAPING INCRÉMENTAL : Seulement les saisons manquantes
[2020, 2021, 2022, 2023, 2024, 2025, 2026]
SEASONS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

# Tous les mois possibles (BBRef gère les mois vides sans erreur)
MONTHS = ["october", "november", "december", "january", "february", "march", "april", "may", "june", "july", "august"]

BASE_URL = "https://www.basketball-reference.com"

# --- GESTION DU DRIVER ---

def setup_driver():
    chrome_options = Options()
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
    chrome_options.add_argument("--user-agent=Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36")
    # Tu peux décommenter la ligne suivante pour ne pas voir la fenêtre (Headless)
    # chrome_options.add_argument("--headless") 
    
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    return driver

# --- FONCTION PRINCIPALE ---

def scrape_full_schedule():
    driver = setup_driver()
    all_matches = []
    
    try:
        print(f"🚀 Démarrage du scraping pour les saisons : {SEASONS}...")
        
        for season in SEASONS:
            print(f"\n📚 Traitement de la Saison {season}...")
            
            for month in MONTHS:
                url = BASE_URL + f"/leagues/NBA_{season}_games-{month}.html"
                
                try:
                    success = False
                    for attempt in range(4):
                        time.sleep(random.uniform(1.5, 3.5))
                        driver.get(url)
                        time.sleep(2)
                        soup = BeautifulSoup(driver.page_source, 'html.parser')
                        if "too many requests" in soup.get_text(strip=True).lower():
                            wait = 5 * (attempt + 1)
                            print(f"   🔄 429 sur {month} {season}, retry dans {wait}s...")
                            time.sleep(wait)
                            continue

                        table = soup.find("table", id="schedule")
                        if not table:
                            print(f"   ⚪ {month.capitalize()} : Aucune table trouvée")
                            break

                        success = True
                        break

                    if not success:
                        print(f"   ❌ Abandon sur {month} {season} (trop de 429)")
                        continue
                    
                    rows = table.find("tbody").find_all("tr")
                    print(f"   📅 {month.capitalize()} : {len(rows)} lignes trouvées.", end="\r")
                    
                    for row in rows:
                        if row.get("class") and "thead" in row.get("class"): continue
                        
                        cols = row.find_all(["th", "td"])
                        
                        if len(cols) < 7: continue

                        if not cols[3].text or not cols[5].text: 
                            continue 
                        
                        date_txt = cols[0].text
                        visitor_team = cols[2].text
                        visitor_pts = cols[3].text
                        home_team = cols[4].text
                        home_pts = cols[5].text
                        
                        box_col = cols[6]
                        link_tag = box_col.find("a")
                        box_link = link_tag['href'] if link_tag else None
                        
                        all_matches.append({
                            "season": season,
                            "date": date_txt,
                            "home_team": home_team,
                            "away_team": visitor_team,
                            "home_pts": home_pts,
                            "away_pts": visitor_pts,
                            "box_link": box_link,
                            "home_star_missing": 0,
                            "away_star_missing": 0
                        })
                        
                except Exception as e:
                    print(f"   ❌ Erreur sur {month} {season}: {e}")
                    continue

    finally:
        driver.quit()
        
    return pd.DataFrame(all_matches)

if __name__ == "__main__":
    df_new = scrape_full_schedule()
    
    if not df_new.empty:
        df_new["date"] = pd.to_datetime(df_new["date"])
        
        filename = "nba_games_selenium.csv"
        
        try:
            df_old = pd.read_csv(filename)
            df_old["date"] = pd.to_datetime(df_old["date"])
            
            df_combined = pd.concat([df_old, df_new], ignore_index=True)
            df_combined = df_combined.drop_duplicates(subset=["date", "home_team", "away_team"], keep="last")
            df_combined = df_combined.sort_values("date").reset_index(drop=True)
            
            print(f"\n📊 Ancien fichier : {len(df_old)} matchs")
            print(f"📊 Nouvellement scrappés : {len(df_new)} matchs")
            print(f"📊 Total après fusion : {len(df_combined)} matchs")
            
            df_combined.to_csv(filename, index=False)
            
        except FileNotFoundError:
            df_new.to_csv(filename, index=False)
            print(f"\n\n🎉 TERMINE ! {len(df_new)} matchs récupérés.")
        
        print(f"Fichier sauvegardé : {filename}")
        print("➡️  PROCHAINE ÉTAPE : Lance 'fix_stars_final.py' pour détecter les blessures.")
    else:
        print("\n❌ Aucun match récupéré. Vérifie ta connexion ou le blocage.")