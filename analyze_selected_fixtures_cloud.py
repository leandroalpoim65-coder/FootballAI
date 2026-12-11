from __future__ import annotations

import os

import pandas as pd
from libsql_client import create_client_sync

from dashboard_stats import build_over25_support_table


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


def load_history(fixtures: pd.DataFrame) -> pd.DataFrame:
    url = os.getenv("TURSO_DATABASE_URL", "").strip()
    token = os.getenv("TURSO_AUTH_TOKEN", "").strip()
    if not url or not token:
        raise RuntimeError("Turso credentials are not configured.")
    if url.startswith("libsql://"):
        url = "https://" + url.removeprefix("libsql://")

    start = (
        pd.to_datetime(fixtures["date"].min()) - pd.DateOffset(years=3)
    ).strftime("%Y-%m-%d")
    end = fixtures["date"].max()
    connection = create_client_sync(url, auth_token=token)
    try:
        result = connection.execute(
            """
            SELECT date, league, home_team, away_team, home_goals, away_goals
            FROM matches
            WHERE date >= ? AND date < ?
              AND home_goals IS NOT NULL AND away_goals IS NOT NULL
            ORDER BY date
            """,
            (start, end),
        )
        return pd.DataFrame(
            [row.astuple() for row in result.rows],
            columns=result.columns,
        )
    finally:
        connection.close()


def main() -> None:
    fixtures = pd.DataFrame(
        FIXTURES,
        columns=["date", "league", "home_team", "away_team"],
    )
    fixtures["time"] = ""
    history = load_history(fixtures)
    forecasts = build_over25_support_table(fixtures, history)

    print("Selected fixtures — experimental model probabilities")
    print(f"Historical rows loaded: {len(history)}")
    for _, row in forecasts.iterrows():
        home, away = row["home_team"], row["away_team"]
        if pd.isna(row["expected_home_goals"]):
            print(
                f"SKIP {row['date']} | {home} vs {away} | insufficient team/league history"
            )
            continue
        print(
            f"{row['date']} | {row['league']} | {home} vs {away} | "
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
