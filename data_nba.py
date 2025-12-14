-- Active: 1741189965576@@127.0.0.1@3306
import time
import pandas as pd

SEASONS = [2022, 2023, 2024, 2025]

MONTHS = [
    "october", "november", "december",
    "january", "february", "march",
    "april"
]

BASE_URL = "https://www.basketball-reference.com/leagues/NBA_{}_games-{}.html"


def scrape_season_games(season: int) -> pd.DataFrame:

    print(f"\nScraping season {season}...")
    season_games = []

    for month in MONTHS:
        url = BASE_URL.format(season, month)
        print(f"  → {month.capitalize()}")

        try:
            tables = pd.read_html(url)
            df_month = pd.concat(tables, ignore_index=True)

            df_month = df_month[df_month["Date"] != "Date"]

            df_month = df_month.dropna(subset=["PTS", "PTS.1"])

            df_month = df_month.rename(columns={
                "Visitor/Neutral": "away_team",
                "Home/Neutral": "home_team",
                "PTS": "away_pts",
                "PTS.1": "home_pts"
            })

            df_month["season"] = season
            season_games.append(df_month)

            time.sleep(2)

        except ValueError:
            print(f"    {month} non disponible")
            continue

    df_season = pd.concat(season_games, ignore_index=True)

    df_season["date"] = pd.to_datetime(df_season["Date"])
    df_season["home_win"] = (df_season["home_pts"] > df_season["away_pts"]).astype(int)

    return df_season


def main():
    all_games = []

    for season in SEASONS:
        df_season = scrape_season_games(season)
        all_games.append(df_season)

    df_all = pd.concat(all_games, ignore_index=True)
    df_all = df_all.sort_values("date")

    output_path = "Desktop/M2 S1/ws/projet/nba_games_raw.csv"
    df_all.to_csv(output_path, index=False)

    print(df_all["season"].value_counts())
    print(df_all.head())


if __name__ == "__main__":
    main()

    
