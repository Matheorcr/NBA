import pandas as pd
from collections import defaultdict
import math

INPUT_PATH = "nba_games_raw.csv"
OUTPUT_PATH = "nba_games_features_elo.csv"

BASE_ELO = 1500
K = 20
HOME_ADVANTAGE = 100


def expected_score(elo_a, elo_b):
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))


def build_elo(df):
    df = df.sort_values("date").reset_index(drop=True)
    elo = defaultdict(lambda: BASE_ELO)

    elo_features = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]

        home_elo = elo[home] + HOME_ADVANTAGE
        away_elo = elo[away]

        exp_home = expected_score(home_elo, away_elo)

        elo_features.append({
            "home_elo": elo[home],
            "away_elo": elo[away],
            "elo_diff": home_elo - away_elo,
            "elo_home_win_prob": exp_home
        })

        # Mise à jour après match
        outcome = row["home_win"]
        elo[home] += K * (outcome - exp_home)
        elo[away] += K * ((1 - outcome) - (1 - exp_home))

    return pd.concat([df, pd.DataFrame(elo_features)], axis=1)


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df_elo = build_elo(df)
    df_elo.to_csv(OUTPUT_PATH, index=False)
    print("ELO features created")


if __name__ == "__main__":
    main()
