from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from dashboard_stats import build_over25_support_table
from validate_market_value import PRICE_COLUMNS, load_matches


def run_research(frames: dict[str, pd.DataFrame]) -> dict:
    for earlier, later in (
        ("history", "development1"),
        ("development1", "development2"),
        ("development2", "evaluation"),
    ):
        if frames[earlier].empty or frames[later].empty:
            raise ValueError("Each period must contain completed matches.")
        if frames[earlier]["date"].max() >= frames[later]["date"].min():
            raise ValueError(f"{earlier} must end strictly before {later} begins.")

    history = pd.concat(frames.values(), ignore_index=True)
    games = history.loc[history["period"] != "history"].reset_index(drop=True)
    forecasts = build_over25_support_table(games, history)
    records = []
    for index, game in games.iterrows():
        forecast = forecasts.iloc[index]
        prices = pd.to_numeric(game[PRICE_COLUMNS], errors="coerce").to_numpy(dtype=float)
        probabilities = np.array(
            [
                forecast["model_home_win_probability"],
                forecast["model_draw_probability"],
                forecast["model_away_win_probability"],
                forecast["model_o25_probability"],
                forecast["model_u25_probability"],
            ],
            dtype=float,
        )
        if (
            not np.isfinite(probabilities).all()
            or not np.isfinite(prices).all()
            or (prices <= 1).any()
        ):
            continue
        market = 1 / prices
        market[:3] /= market[:3].sum()
        market[3:] /= market[3:].sum()
        home, away = float(game["home_goals"]), float(game["away_goals"])
        outcome = np.array(
            [home > away, home == away, home < away, home + away > 2.5, home + away < 2.5],
            dtype=int,
        )
        records.append((game["period"], probabilities, market, prices, outcome))
    if not records:
        raise ValueError("No matches have sufficient history and complete odds.")

    periods = np.array([record[0] for record in records])
    model, market, prices, outcomes = [
        np.stack([record[index] for record in records]) for index in (1, 2, 3, 4)
    ]

    def evaluate(weight: float, max_odd: float, threshold: float, scope: str) -> dict:
        probabilities = weight * model + (1 - weight) * market
        ev = probabilities * prices - 1
        eligible = (ev > threshold) & (prices <= max_odd)
        if scope == "1x2":
            eligible[:, 3:] = False
        elif scope == "totals":
            eligible[:, :3] = False
        ranked = np.where(eligible, ev, -np.inf)
        best = ranked.argmax(axis=1)
        chosen = np.isfinite(ranked[np.arange(len(best)), best])
        wins = outcomes[np.arange(len(best)), best]
        returns = wins * prices[np.arange(len(best)), best] - 1
        summary = {}
        for period in ("development1", "development2", "evaluation"):
            mask = chosen & (periods == period)
            count = int(mask.sum())
            summary[period] = {
                "evaluated_games": int((periods == period).sum()),
                "selections": count,
                "wins": int(wins[mask].sum()),
                "profit_units": float(returns[mask].sum()),
                "roi": float(returns[mask].mean()) if count else None,
            }
        return summary

    candidates = []
    for weight, max_odd, threshold, scope in itertools.product(
        (0.25, 0.5, 1.0), (3.0, 5.0, 100.0), (0.0, 0.1), ("all", "1x2", "totals")
    ):
        metrics = evaluate(weight, max_odd, threshold, scope)
        if min(metrics[p]["selections"] for p in ("development1", "development2")) < 80:
            continue
        score = min(metrics[p]["roi"] for p in ("development1", "development2"))
        candidates.append(
            (score, {"model_weight": weight, "max_odd": max_odd, "min_ev": threshold, "markets": scope}, metrics)
        )
    if not candidates:
        raise ValueError("No candidate has 80 selections in each development period.")
    score, parameters, metrics = max(candidates, key=lambda candidate: candidate[0])
    return {
        "variants_tested": 54,
        "eligible_variants": len(candidates),
        "selection_rule": "highest worst development-period ROI, minimum 80 selections per period",
        "best_worst_development_roi": score,
        "best_parameters": parameters,
        "best_results": metrics,
        "baseline_results": evaluate(1.0, float("inf"), 0.0, "all"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explore fixed odds strategies using local football-data.co.uk CSV files."
    )
    for period in ("history", "development1", "development2", "evaluation"):
        parser.add_argument(f"--{period}", nargs="+", required=True, metavar="CSV")
    args = parser.parse_args()
    frames = {
        period: load_matches(getattr(args, period), period)
        for period in ("history", "development1", "development2", "evaluation")
    }
    print(json.dumps(run_research(frames), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
