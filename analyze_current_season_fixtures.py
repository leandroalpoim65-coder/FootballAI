from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from dashboard_stats import build_over25_support_table
from update_results_cloud import (
    APP_TIMEZONE,
    FOOTBALL_DATA_DIVISION,
    fetch_football_data_league,
    football_data_season_code,
    season_start_for,
)


FIXTURES = [
    ("2026-12-11", "Spain", "Elche", "Sevilla"),
    ("2026-12-11", "Italy", "Udinese", "Frosinone"),
    ("2026-12-11", "Germany", "Hamburger SV", "Schalke 04"),
    ("2026-12-11", "France", "Auxerre", "Toulouse"),
    ("2026-12-12", "England", "Fulham", "Brentford"),
    ("2026-12-12", "England", "Liverpool", "Leeds"),
    ("2026-12-12", "England", "Manchester City", "Chelsea"),
    ("2026-12-13", "England", "Arsenal", "Bournemouth"),
    ("2026-12-13", "England", "Crystal Palace", "Manchester United"),
    ("2026-12-13", "Italy", "Lazio", "Roma"),
    ("2026-12-13", "Italy", "Napoli", "Milan"),
    ("2026-12-14", "Portugal", "Benfica", "Braga"),
    ("2026-12-14", "England", "Hull City", "Tottenham"),
    ("2026-12-14", "Italy", "Juventus", "Monza"),
]

HISTORY_SEASONS = 4
RESULT_COLUMNS = [
    "date",
    "league",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
]


def load_season_results(
    leagues: set[str],
    current_season_start: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    historical_results = []
    current_results = []

    for league in sorted(leagues):
        division = FOOTBALL_DATA_DIVISION.get(league)
        if division is None:
            raise ValueError(f"No Football-Data division configured for {league}.")

        for season_start in range(
            current_season_start - HISTORY_SEASONS + 1,
            current_season_start + 1,
        ):
            season_code = f"{season_start % 100:02d}{(season_start + 1) % 100:02d}"
            rows, error = fetch_football_data_league(
                league,
                division,
                season_code,
            )
            if error:
                if season_start == current_season_start:
                    raise RuntimeError(
                        f"Current-season results unavailable for {league} "
                        f"({season_code}): {error}"
                    )
                print(f"WARNING: {league} {season_code} unavailable: {error}")
                continue
            historical_results.extend(rows)
            if season_start == current_season_start:
                current_results.extend(rows)

    history = pd.DataFrame(historical_results, columns=RESULT_COLUMNS)
    current = pd.DataFrame(current_results, columns=RESULT_COLUMNS)
    return history, current


def report_walk_forward_accuracy(
    current_results: pd.DataFrame,
    history: pd.DataFrame,
) -> None:
    fixtures = current_results[
        ["date", "league", "home_team", "away_team", "home_goals", "away_goals"]
    ].copy()
    forecasts = build_over25_support_table(fixtures, history)
    valid = forecasts["model_home_win_probability"].notna()
    evaluated = forecasts.loc[valid].reset_index(drop=True)
    actual = fixtures.loc[valid].reset_index(drop=True)
    if evaluated.empty:
        print("Current-season walk-forward accuracy: no eligible forecasts.")
        return

    probability_columns = [
        "model_home_win_probability",
        "model_draw_probability",
        "model_away_win_probability",
    ]
    probabilities = evaluated[probability_columns].to_numpy(dtype=float)
    actual_results = np.where(
        actual["home_goals"] > actual["away_goals"],
        0,
        np.where(actual["home_goals"] < actual["away_goals"], 2, 1),
    )
    one_hot = np.eye(3)[actual_results]
    predicted_results = probabilities.argmax(axis=1)
    print(
        "Current-season walk-forward 1X2: "
        f"{int((predicted_results == actual_results).sum())}/{len(actual_results)} "
        f"({(predicted_results == actual_results).mean():.1%}); "
        f"Brier={np.square(probabilities - one_hot).sum(axis=1).mean():.3f}"
    )

    totals = pd.to_numeric(evaluated["model_o25_probability"], errors="coerce")
    total_valid = totals.notna()
    if total_valid.any():
        actual_over = (
            actual.loc[total_valid, "home_goals"]
            + actual.loc[total_valid, "away_goals"]
            > 2.5
        ).to_numpy(dtype=float)
        over_probabilities = totals.loc[total_valid].to_numpy(dtype=float)
        correct = (over_probabilities >= 0.5) == actual_over.astype(bool)
        print(
            "Current-season walk-forward Over 2.5: "
            f"{int(correct.sum())}/{len(correct)} ({correct.mean():.1%}); "
            f"Brier={np.square(over_probabilities - actual_over).mean():.3f}"
        )


def main() -> None:
    fixtures = pd.DataFrame(
        FIXTURES,
        columns=["date", "league", "home_team", "away_team"],
    )
    fixtures["time"] = ""

    today = datetime.now(APP_TIMEZONE).date()
    current_start = season_start_for(today).year
    current_code = football_data_season_code(today)
    leagues = set(fixtures["league"].astype(str))
    history, current = load_season_results(leagues, current_start)
    history = history.drop_duplicates(
        subset=["date", "league", "home_team", "away_team"],
        keep="last",
    )
    current = current.loc[current["date"] <= today].copy()

    print(f"Current season: {current_code}; data through {today.isoformat()}")
    print(f"Current-season completed matches loaded: {len(current)}")
    for league, group in current.groupby("league"):
        print(f"  {league}: {len(group)} matches; latest {group['date'].max()}")

    report_walk_forward_accuracy(current, history)
    forecasts = build_over25_support_table(fixtures, history)
    print("\nSelected fixture probabilities (1/X/2, current form included)")
    for _, row in forecasts.iterrows():
        if pd.isna(row["expected_home_goals"]):
            print(
                f"SKIP {row['date']} | {row['home_team']} vs {row['away_team']} "
                "| insufficient current-season history"
            )
            continue
        print(
            f"{row['date']} | {row['league']} | "
            f"{row['home_team']} vs {row['away_team']} | "
            f"1={row['model_home_win_probability']:.1%} "
            f"X={row['model_draw_probability']:.1%} "
            f"2={row['model_away_win_probability']:.1%} | "
            f"O2.5={row['model_o25_probability']:.1%} "
            f"BTTS={row['model_btts_probability']:.1%} | "
            f"score={row['most_likely_score']} "
            f"history={row['home_form_sample']}/{row['away_form_sample']} "
            f"league={row['league_sample']} latest={row['league_history_latest_date']}"
        )


if __name__ == "__main__":
    main()
