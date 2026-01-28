import pandas as pd
from collections import defaultdict, deque
from datetime import timedelta
from pathlib import Path

# Chemins relatifs au répertoire du projet
PROJECT_ROOT = Path(__file__).parent.parent
INPUT_PATH = PROJECT_ROOT / "nba_games_raw.csv"
OUTPUT_PATH = PROJECT_ROOT / "nba_games_features.csv"


def build_features(df):
    df = df.sort_values("date").reset_index(drop=True)

    team_stats = defaultdict(lambda: {
        "wins": 0,
        "games": 0,
        "home_wins": 0,
        "home_games": 0,
        "away_wins": 0,
        "away_games": 0,
        "last_game_date": None,
        "streak": 0,
        "recent_pts_for": deque(maxlen=5),
        "recent_pts_against": deque(maxlen=5)
    })

    features = []

    for _, row in df.iterrows():
        home, away = row["home_team"], row["away_team"]
        date = row["date"]

        def days_rest(team):
            last = team_stats[team]["last_game_date"]
            if last is None:
                return 7
            return (date - last).days

        home_rest = days_rest(home)
        away_rest = days_rest(away)

        features.append({
            "home_days_rest": home_rest,
            "away_days_rest": away_rest,
            "home_back_to_back": int(home_rest <= 1),
            "away_back_to_back": int(away_rest <= 1),
            "home_streak": team_stats[home]["streak"],
            "away_streak": team_stats[away]["streak"],
            "home_home_win_rate": (
                team_stats[home]["home_wins"] / team_stats[home]["home_games"]
                if team_stats[home]["home_games"] > 0 else 0.5
            ),
            "away_away_win_rate": (
                team_stats[away]["away_wins"] / team_stats[away]["away_games"]
                if team_stats[away]["away_games"] > 0 else 0.5
            ),
            "home_avg_pts_for_5": (
                sum(team_stats[home]["recent_pts_for"]) / len(team_stats[home]["recent_pts_for"])
                if team_stats[home]["recent_pts_for"] else 110
            ),
            "home_avg_pts_against_5": (
                sum(team_stats[home]["recent_pts_against"]) / len(team_stats[home]["recent_pts_against"])
                if team_stats[home]["recent_pts_against"] else 110
            ),
            "away_avg_pts_for_5": (
                sum(team_stats[away]["recent_pts_for"]) / len(team_stats[away]["recent_pts_for"])
                if team_stats[away]["recent_pts_for"] else 110
            ),
            "away_avg_pts_against_5": (
                sum(team_stats[away]["recent_pts_against"]) / len(team_stats[away]["recent_pts_against"])
                if team_stats[away]["recent_pts_against"] else 110
            )
        })

        home_win = row["home_win"]

        team_stats[home]["games"] += 1
        team_stats[away]["games"] += 1
        team_stats[home]["home_games"] += 1
        team_stats[away]["away_games"] += 1

        team_stats[home]["last_game_date"] = date
        team_stats[away]["last_game_date"] = date

        team_stats[home]["recent_pts_for"].append(row["home_pts"])
        team_stats[home]["recent_pts_against"].append(row["away_pts"])
        team_stats[away]["recent_pts_for"].append(row["away_pts"])
        team_stats[away]["recent_pts_against"].append(row["home_pts"])

        if home_win:
            team_stats[home]["wins"] += 1
            team_stats[home]["home_wins"] += 1
            team_stats[home]["streak"] = max(1, team_stats[home]["streak"] + 1)
            team_stats[away]["streak"] = min(-1, team_stats[away]["streak"] - 1)
        else:
            team_stats[away]["wins"] += 1
            team_stats[away]["away_wins"] += 1
            team_stats[away]["streak"] = max(1, team_stats[away]["streak"] + 1)
            team_stats[home]["streak"] = min(-1, team_stats[home]["streak"] - 1)

    return pd.concat([df, pd.DataFrame(features)], axis=1)


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df_features = build_features(df)
    df_features.to_csv(OUTPUT_PATH, index=False)
    print("features created")


if __name__ == "__main__":
    main()
