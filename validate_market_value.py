from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd

from dashboard_stats import build_over25_support_table
from ml.paper_trade import normalize_league

PRICE_COLUMNS = ["B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"]


def load_matches(paths: list[str], period: str) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path, encoding="utf-8-sig")
        required = {
            "Div", "Date", "Time", "HomeTeam", "AwayTeam", "FTHG", "FTAG",
            *PRICE_COLUMNS,
        }
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        frame = frame[list(required)].copy()
        frame["date"] = pd.to_datetime(
            frame["Date"], dayfirst=True, errors="raise"
        ).dt.strftime("%Y-%m-%d")
        frame["league"] = frame["Div"].map(
            lambda division: normalize_league(normalize_league(None, division))
        )
        frame = frame.rename(
            columns={
                "Time": "time",
                "HomeTeam": "home_team",
                "AwayTeam": "away_team",
                "FTHG": "home_goals",
                "FTAG": "away_goals",
            }
        )
        frame["period"] = period
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).dropna(
        subset=["date", "league", "home_team", "away_team", "home_goals", "away_goals"]
    )


def evaluate_period(games: pd.DataFrame, history: pd.DataFrame) -> dict:
    games = games.reset_index(drop=True)
    forecasts = build_over25_support_table(games, history)
    probabilities, markets, odds, results = [], [], [], []
    for index, game in games.iterrows():
        forecast = forecasts.iloc[index]
        prices = pd.to_numeric(game[PRICE_COLUMNS], errors="coerce").to_numpy(dtype=float)
        model = np.array(
            [
                forecast["model_home_win_probability"],
                forecast["model_draw_probability"],
                forecast["model_away_win_probability"],
                forecast["model_o25_probability"],
                forecast["model_u25_probability"],
            ],
            dtype=float,
        )
        if not np.isfinite(model).all() or not np.isfinite(prices).all() or (prices <= 1).any():
            continue
        implied = 1.0 / prices
        implied[:3] /= implied[:3].sum()
        implied[3:] /= implied[3:].sum()
        home, away = float(game["home_goals"]), float(game["away_goals"])
        outcome = np.array(
            [home > away, home == away, home < away, home + away > 2.5, home + away < 2.5],
            dtype=int,
        )
        probabilities.append(model)
        markets.append(implied)
        odds.append(prices)
        results.append(outcome)

    summary = {"games": len(games), "evaluated": len(probabilities)}
    if not probabilities:
        return summary
    model, market, prices, outcomes = map(
        np.stack, (probabilities, markets, odds, results)
    )
    expected_returns = model * prices - 1
    best = expected_returns.argmax(axis=1)
    selected_rows = np.flatnonzero(expected_returns[np.arange(len(best)), best] > 0)
    selected_sides = best[selected_rows]
    wins = outcomes[selected_rows, selected_sides]
    selected_model = model[selected_rows, selected_sides]
    profit = wins * prices[selected_rows, selected_sides] - 1
    summary.update(
        {
            "model_brier_1x2": float(np.mean(np.sum((model[:, :3] - outcomes[:, :3]) ** 2, axis=1))),
            "market_brier_1x2": float(np.mean(np.sum((market[:, :3] - outcomes[:, :3]) ** 2, axis=1))),
            "model_brier_over25": float(np.mean((model[:, 3] - outcomes[:, 3]) ** 2)),
            "market_brier_over25": float(np.mean((market[:, 3] - outcomes[:, 3]) ** 2)),
            "selections": len(selected_rows),
            "wins": int(wins.sum()),
            "mean_selection_probability": float(selected_model.mean()) if len(wins) else None,
            "hit_rate": float(wins.mean()) if len(wins) else None,
            "mean_estimated_ev": float(expected_returns[selected_rows, selected_sides].mean()) if len(wins) else None,
            "profit_units": float(profit.sum()),
            "roi": float(profit.mean()) if len(wins) else None,
        }
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Walk-forward comparison using local football-data.co.uk CSV files."
    )
    for period in ("history", "development", "evaluation"):
        parser.add_argument(f"--{period}", nargs="+", required=True, metavar="CSV")
    args = parser.parse_args()
    frames = {
        period: load_matches(getattr(args, period), period)
        for period in ("history", "development", "evaluation")
    }
    for earlier, later in (("history", "development"), ("development", "evaluation")):
        if frames[earlier].empty or frames[later].empty:
            raise ValueError("Each period must contain completed matches.")
        if frames[earlier]["date"].max() >= frames[later]["date"].min():
            raise ValueError(f"{earlier} must end strictly before {later} begins.")
    history = pd.concat(frames.values(), ignore_index=True)
    report = {}
    for period in ("development", "evaluation"):
        games = frames[period]
        report[period] = {
            "all": evaluate_period(games, history),
            "leagues": {
                league: evaluate_period(group, history)
                for league, group in games.groupby("league")
            },
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
