# --- HISTORIQUE DES STARS (Basé sur Win Shares & Impact) ---
STAR_HISTORY_BASE = {
    # Saison 2019-2020 (Bulle Orlando)
    2020: {
        "Atlanta Hawks": "Trae Young", "Boston Celtics": "Jayson Tatum", "Brooklyn Nets": "Spencer Dinwiddie",
        "Charlotte Hornets": "Devonte' Graham", "Chicago Bulls": "Zach LaVine", "Cleveland Cavaliers": "Kevin Love",
        "Dallas Mavericks": "Luka Dončić", "Denver Nuggets": "Nikola Jokić", "Detroit Pistons": "Christian Wood",
        "Golden State Warriors": "Damion Lee", # Curry/Klay blessés toute l'année
        "Houston Rockets": "James Harden", "Indiana Pacers": "Domantas Sabonis", "Los Angeles Clippers": "Kawhi Leonard",
        "Los Angeles Lakers": "Anthony Davis", "Memphis Grizzlies": "Ja Morant", "Miami Heat": "Jimmy Butler",
        "Milwaukee Bucks": "Giannis Antetokounmpo", "Minnesota Timberwolves": "Karl-Anthony Towns", "New Orleans Pelicans": "Brandon Ingram",
        "New York Knicks": "Julius Randle", "Oklahoma City Thunder": "Chris Paul", "Orlando Magic": "Nikola Vučević",
        "Philadelphia 76ers": "Joel Embiid", "Phoenix Suns": "Devin Booker", "Portland Trail Blazers": "Damian Lillard",
        "Sacramento Kings": "De'Aaron Fox", "San Antonio Spurs": "DeMar DeRozan", "Toronto Raptors": "Pascal Siakam",
        "Utah Jazz": "Rudy Gobert", "Washington Wizards": "Bradley Beal"
    },
    # Saison 2020-2021
    2021: {
        "Atlanta Hawks": "Trae Young", "Boston Celtics": "Jayson Tatum", "Brooklyn Nets": "Kyrie Irving", # Harden arrive en cours
        "Charlotte Hornets": "Terry Rozier", "Chicago Bulls": "Zach LaVine", "Cleveland Cavaliers": "Collin Sexton",
        "Dallas Mavericks": "Luka Dončić", "Denver Nuggets": "Nikola Jokić", "Detroit Pistons": "Jerami Grant",
        "Golden State Warriors": "Stephen Curry", "Houston Rockets": "Christian Wood", # Harden parti
        "Indiana Pacers": "Domantas Sabonis", "Los Angeles Clippers": "Kawhi Leonard", "Los Angeles Lakers": "LeBron James",
        "Memphis Grizzlies": "Ja Morant", "Miami Heat": "Jimmy Butler", "Milwaukee Bucks": "Giannis Antetokounmpo",
        "Minnesota Timberwolves": "Karl-Anthony Towns", "New Orleans Pelicans": "Zion Williamson", "New York Knicks": "Julius Randle",
        "Oklahoma City Thunder": "Shai Gilgeous-Alexander", "Orlando Magic": "Nikola Vučević", "Philadelphia 76ers": "Joel Embiid",
        "Phoenix Suns": "Chris Paul", "Portland Trail Blazers": "Damian Lillard", "Sacramento Kings": "De'Aaron Fox",
        "San Antonio Spurs": "DeMar DeRozan", "Toronto Raptors": "Pascal Siakam", "Utah Jazz": "Rudy Gobert",
        "Washington Wizards": "Bradley Beal"
    },
    # Saison 2021-2022
    2022: {
        "Atlanta Hawks": "Trae Young", "Boston Celtics": "Jayson Tatum", "Brooklyn Nets": "Kevin Durant",
        "Charlotte Hornets": "LaMelo Ball", "Chicago Bulls": "DeMar DeRozan", "Cleveland Cavaliers": "Darius Garland",
        "Dallas Mavericks": "Luka Dončić", "Denver Nuggets": "Nikola Jokić", "Detroit Pistons": "Saddiq Bey",
        "Golden State Warriors": "Stephen Curry", "Houston Rockets": "Christian Wood", "Indiana Pacers": "Tyrese Haliburton",
        "Los Angeles Clippers": "Paul George", "Los Angeles Lakers": "LeBron James", "Memphis Grizzlies": "Ja Morant",
        "Miami Heat": "Jimmy Butler", "Milwaukee Bucks": "Giannis Antetokounmpo", "Minnesota Timberwolves": "Karl-Anthony Towns",
        "New Orleans Pelicans": "Brandon Ingram", "New York Knicks": "Julius Randle", "Oklahoma City Thunder": "Shai Gilgeous-Alexander",
        "Orlando Magic": "Wendell Carter Jr.", "Philadelphia 76ers": "Joel Embiid", "Phoenix Suns": "Devin Booker",
        "Portland Trail Blazers": "Damian Lillard", "Sacramento Kings": "De'Aaron Fox", "San Antonio Spurs": "Dejounte Murray",
        "Toronto Raptors": "Pascal Siakam", "Utah Jazz": "Donovan Mitchell", "Washington Wizards": "Bradley Beal"
    },
    # Saison 2022-2023
    2023: {
        "Atlanta Hawks": "Trae Young", "Boston Celtics": "Jayson Tatum", "Brooklyn Nets": "Mikal Bridges", # Après les trades
        "Charlotte Hornets": "LaMelo Ball", "Chicago Bulls": "DeMar DeRozan", "Cleveland Cavaliers": "Donovan Mitchell",
        "Dallas Mavericks": "Luka Dončić", "Denver Nuggets": "Nikola Jokić", "Detroit Pistons": "Bojan Bogdanović",
        "Golden State Warriors": "Stephen Curry", "Houston Rockets": "Alperen Şengün", "Indiana Pacers": "Tyrese Haliburton",
        "Los Angeles Clippers": "Kawhi Leonard", "Los Angeles Lakers": "LeBron James", "Memphis Grizzlies": "Ja Morant",
        "Miami Heat": "Jimmy Butler", "Milwaukee Bucks": "Giannis Antetokounmpo", "Minnesota Timberwolves": "Anthony Edwards",
        "New Orleans Pelicans": "Zion Williamson", "New York Knicks": "Jalen Brunson", "Oklahoma City Thunder": "Shai Gilgeous-Alexander",
        "Orlando Magic": "Paolo Banchero", "Philadelphia 76ers": "Joel Embiid", "Phoenix Suns": "Devin Booker",
        "Portland Trail Blazers": "Damian Lillard", "Sacramento Kings": "De'Aaron Fox", "San Antonio Spurs": "Keldon Johnson",
        "Toronto Raptors": "Pascal Siakam", "Utah Jazz": "Lauri Markkanen", "Washington Wizards": "Kristaps Porziņģis"
    },
    # Saison 2023-2024
    2024: {
        "Atlanta Hawks": "Trae Young", "Boston Celtics": "Jayson Tatum", "Brooklyn Nets": "Mikal Bridges",
        "Charlotte Hornets": "LaMelo Ball", "Chicago Bulls": "DeMar DeRozan", "Cleveland Cavaliers": "Donovan Mitchell",
        "Dallas Mavericks": "Luka Dončić", "Denver Nuggets": "Nikola Jokić", "Detroit Pistons": "Cade Cunningham",
        "Golden State Warriors": "Stephen Curry", "Houston Rockets": "Alperen Şengün", "Indiana Pacers": "Tyrese Haliburton",
        "Los Angeles Clippers": "Kawhi Leonard", "Los Angeles Lakers": "LeBron James", "Memphis Grizzlies": "Ja Morant",
        "Miami Heat": "Jimmy Butler", "Milwaukee Bucks": "Giannis Antetokounmpo", "Minnesota Timberwolves": "Anthony Edwards",
        "New Orleans Pelicans": "Zion Williamson", "New York Knicks": "Jalen Brunson", "Oklahoma City Thunder": "Shai Gilgeous-Alexander",
        "Orlando Magic": "Paolo Banchero", "Philadelphia 76ers": "Joel Embiid", "Phoenix Suns": "Kevin Durant",
        "Portland Trail Blazers": "Anfernee Simons", "Sacramento Kings": "De'Aaron Fox", "San Antonio Spurs": "Victor Wembanyama",
        "Toronto Raptors": "Scottie Barnes", "Utah Jazz": "Lauri Markkanen", "Washington Wizards": "Kyle Kuzma"
    }
}

# --- GESTION DES TRADES MAJEURS (Overrides) ---
# Format : (Date_Début, Date_Fin, Equipe, Joueur_Star_Temporaire_ou_Nouveau)
TRADE_OVERRIDES = [
    # James Harden : Houston -> Brooklyn (Jan 2021)
    ("2021-01-14", "2022-02-10", "Brooklyn Nets", "James Harden"),
    # James Harden : Brooklyn -> Sixers (Fév 2022)
    ("2022-02-10", "2023-10-30", "Philadelphia 76ers", "James Harden"),
    # Kevin Durant : Brooklyn -> Phoenix (Fév 2023)
    ("2023-02-09", "2099-12-31", "Phoenix Suns", "Kevin Durant"),
    # Kyrie Irving : Brooklyn -> Dallas (Fév 2023)
    ("2023-02-06", "2099-12-31", "Dallas Mavericks", "Kyrie Irving"),
    # Damian Lillard : Portland -> Milwaukee (Sept 2023)
    ("2023-10-01", "2099-12-31", "Milwaukee Bucks", "Damian Lillard"),
]

def get_star_player(team, date_obj, season):
    """Récupère la star active à une date donnée."""
    # 1. Vérifier les Trades (Prioritaire)
    date_str = date_obj.strftime("%Y-%m-%d")
    for start, end, tm, player in TRADE_OVERRIDES:
        if tm == team and start <= date_str <= end:
            return player

    # 2. Base historique
    # Si on est en saison 2024, on regarde la liste 2024 (ou 2023 si on veut être puriste N-1, 
    # mais utiliser la liste de l'année courante est acceptable pour les Win Shares)
    stars_season = STAR_HISTORY_BASE.get(season)
    
    # Fallback si l'année n'existe pas (ex: 2025) -> Prendre 2024
    if not stars_season:
        stars_season = STAR_HISTORY_BASE.get(2024)
        
    return stars_season.get(team)