from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

PRICE_COLUMNS = ("B365H", "B365D", "B365A", "B365>2.5", "B365<2.5")
CONSENSUS_COLUMNS = ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5")
CLOSING_COLUMNS = ("B365CH", "B365CD", "B365CA", "B365C>2.5", "B365C<2.5")
MARKETS = {
    "all": (0, 1, 2, 3, 4),
    "1x2": (0, 1, 2),
    "totals": (3, 4),
    "home": (0,),
    "draw": (1,),
    "away": (2,),
    "over": (3,),
    "under": (4,),
}


def load_games(paths: list[Path]) -> tuple[list[dict], dict]:
    games = []
    counts = Counter()
    seen = set()
    required = {"Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", *PRICE_COLUMNS, *CONSENSUS_COLUMNS}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
            for row in reader:
                counts["rows"] += 1
                try:
                    date = datetime.strptime(row["Date"], "%d/%m/%Y").date()
                    home, away = int(row["FTHG"]), int(row["FTAG"])
                except ValueError:
                    counts["uncompleted_or_invalid"] += 1
                    continue
                key = (row["Div"], date, row["HomeTeam"], row["AwayTeam"])
                if key in seen:
                    raise ValueError(f"Duplicate fixture in {path}: {key}")
                seen.add(key)
                try:
                    prices = [float(row[column]) for column in PRICE_COLUMNS]
                    consensus = [float(row[column]) for column in CONSENSUS_COLUMNS]
                except (TypeError, ValueError):
                    counts["missing_prices"] += 1
                    continue
                if any(not math.isfinite(value) or value <= 1 for value in prices + consensus):
                    counts["invalid_prices"] += 1
                    continue
                implied = [1 / value for value in consensus]
                prob = (
                    [value / sum(implied[:3]) for value in implied[:3]]
                    + [value / sum(implied[3:]) for value in implied[3:]]
                )
                outcomes = (
                    home > away, home == away, home < away, home + away > 2.5, home + away < 2.5
                )
                closing = []
                for column in CLOSING_COLUMNS:
                    try:
                        value = float(row.get(column, ""))
                    except (TypeError, ValueError):
                        value = None
                    closing.append(
                        value if value is not None and math.isfinite(value) and value > 1 else None
                    )
                games.append(
                    {
                        "key": key,
                        "prices": prices,
                        "probabilities": prob,
                        "outcomes": outcomes,
                        "closing": closing,
                    }
                )
    counts["eligible_matches"] = len(games)
    return games, dict(counts)


def select(game: dict, *, scope: str, max_odd: float, min_ev: float) -> int | None:
    options = []
    for index in MARKETS[scope]:
        price = game["prices"][index]
        ev = game["probabilities"][index] * price - 1
        if price <= max_odd and ev > min_ev:
            options.append((ev, -index, index))
    return max(options)[2] if options else None


def simulate(games: list[dict], *, scope: str, max_odd: float, min_ev: float) -> list[dict]:
    bets = []
    for game in games:
        index = select(game, scope=scope, max_odd=max_odd, min_ev=min_ev)
        if index is None:
            continue
        price = game["prices"][index]
        close = game["closing"][index]
        bets.append(
            {
                "win": game["outcomes"][index],
                "return": price - 1 if game["outcomes"][index] else -1.0,
                "clv": price / close - 1 if close is not None else None,
            }
        )
    return bets


def summary(bets: list[dict]) -> dict:
    returns = [bet["return"] for bet in bets]
    clv = [bet["clv"] for bet in bets if bet["clv"] is not None]
    return {
        "selections": len(bets),
        "wins": sum(bet["win"] for bet in bets),
        "profit_units": round(sum(returns), 3),
        "roi": mean(returns) if returns else None,
        "closing_odds_available": len(clv),
        "mean_clv": mean(clv) if clv else None,
    }


def bootstrap_roi_interval(returns: list[float], *, repetitions: int = 2000) -> list[float] | None:
    if not returns:
        return None
    randomizer = random.Random(42)
    means = sorted(mean(randomizer.choices(returns, k=len(returns))) for _ in range(repetitions))
    return [means[int(repetitions * 0.025)], means[int(repetitions * 0.975)]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Research bookmaker versus consensus, one selection per match.")
    for period in ("dev1", "dev2", "dev3", "later", "other"):
        parser.add_argument(f"--{period}", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    dev = {}
    data_counts = {}
    for period in ("dev1", "dev2", "dev3"):
        dev[period], data_counts[period] = load_games(getattr(args, period))
        if not dev[period]:
            raise ValueError(f"No eligible games in {period}")
    for before, after in (("dev1", "dev2"), ("dev2", "dev3")):
        if max(g["key"][1] for g in dev[before]) >= min(g["key"][1] for g in dev[after]):
            raise ValueError(f"{before} must end before {after} begins")

    candidates = []
    for scope, max_odd, min_ev in itertools.product(MARKETS, (3.0, 5.0, 10.0), (0.0, 0.02, 0.05, 0.10)):
        params = {"scope": scope, "max_odd": max_odd, "min_ev": min_ev}
        results = {period: simulate(games, **params) for period, games in dev.items()}
        if min(len(result) for result in results.values()) < 40:
            continue
        candidates.append(
            (min(mean(bet["return"] for bet in result) for result in results.values()), params, results)
        )
    if not candidates:
        raise ValueError("No candidate has 40 selections in every development period.")
    score, params, chosen_dev = max(candidates, key=lambda item: item[0])

    later, data_counts["later"] = load_games(args.later)
    other, data_counts["other"] = load_games(args.other)
    if later and max(g["key"][1] for g in dev["dev3"]) >= min(g["key"][1] for g in later):
        raise ValueError("Later data must begin after dev3 ends")
    dev_keys = {game["key"] for games in dev.values() for game in games}
    if dev_keys.intersection(game["key"] for game in other):
        raise ValueError("Other-league data overlaps development fixtures")
    dev_leagues = {game["key"][0] for games in dev.values() for game in games}
    if dev_leagues.intersection(game["key"][0] for game in other):
        raise ValueError("Other-league data must use different competitions from development")
    validation = {"later": simulate(later, **params), "other": simulate(other, **params)}
    report = {
        "data": data_counts,
        "variants_tested": len(MARKETS) * 3 * 4,
        "eligible_variants": len(candidates),
        "positive_in_every_development_period": sum(item[0] > 0 for item in candidates),
        "selection_rule": "maximise minimum development-period ROI, at least 40 selections per period",
        "selected_parameters": params,
        "development": {period: summary(returns) for period, returns in chosen_dev.items()},
        "validation": {
            period: {
                **summary(bets),
                "bootstrap_roi_95pct": bootstrap_roi_interval([bet["return"] for bet in bets]),
            }
            for period, bets in validation.items()
        },
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
