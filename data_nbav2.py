import time
import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager

# --- CONFIGURATION ---

# On prend large : de la saison 2019-2020 à 2024-2025
SEASONS = [2020, 2021, 2022, 2023, 2024, 2025]

# Tous les mois possibles (BBRef gère les mois vides sans erreur)
MONTHS = ["october", "november", "december", "january", "february", "march", "april", "may", "june", "july", "august"]

BASE_URL = "https://www.basketball-reference.com"

# --- GESTION DU DRIVER ---

def setup_driver():
    chrome_options = Options()
    chrome_options.add_argument("--disable-blink-features=AutomationControlled")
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
        print("🚀 Démarrage du scraping massif (Historique 2020-2025)...")
        
        for season in SEASONS:
            print(f"\n📚 Traitement de la Saison {season}...")
            
            for month in MONTHS:
                url = BASE_URL + f"/leagues/NBA_{season}_games-{month}.html"
                
                try:
                    driver.get(url)
                    # Petite pause pour ne pas brusquer le serveur
                    # time.sleep(1) 
                    
                    soup = BeautifulSoup(driver.page_source, 'html.parser')
                    table = soup.find("table", id="schedule")
                    
                    if not table:
                        # Ce n'est pas grave, ça veut dire qu'il n'y a pas de matchs ce mois-là (ex: Août)
                        continue
                    
                    rows = table.find("tbody").find_all("tr")
                    print(f"   📅 {month.capitalize()} : {len(rows)} lignes trouvées.", end="\r")
                    
                    for row in rows:
                        # Ignorer les headers répétés
                        if row.get("class") and "thead" in row.get("class"): continue
                        
                        cols = row.find_all(["th", "td"])
                        
                        # Vérif structure
                        if len(cols) < 7: continue
                        
                        # Vérif match joué (Scores présents)
                        # Indices BBRef : Date(0), Time(1), Vis(2), VisPts(3), Home(4), HomePts(5), Box(6)
                        if not cols[3].text or not cols[5].text: 
                            continue 
                        
                        date_txt = cols[0].text
                        visitor_team = cols[2].text
                        visitor_pts = cols[3].text
                        home_team = cols[4].text
                        home_pts = cols[5].text
                        
                        # Récup lien Box Score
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
                            # On met 0 par défaut pour l'instant, on remplira avec le script de correction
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
    df = scrape_full_schedule()
    
    if not df.empty:
        # Nettoyage basique
        df["date"] = pd.to_datetime(df["date"])
        
        filename = "nba_games_selenium.csv"
        df.to_csv(filename, index=False)
        
        print(f"\n\n🎉 TERMINE ! {len(df)} matchs récupérés.")
        print(f"Fichier sauvegardé : {filename}")
        print("➡️  PROCHAINE ÉTAPE : Lance 'fix_stars_final.py' pour détecter les blessures.")
    else:
        print("\n❌ Aucun match récupéré. Vérifie ta connexion ou le blocage.")