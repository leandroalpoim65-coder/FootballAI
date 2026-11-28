from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any


MIN_DEVELOPMENT_PICKS = 50
MIN_HOLDOUT_PICKS = 30


@dataclass(frozen=True)
class Strategy:
    key: str
    name: str
    min_probability: float
    min_ev: float
    min_odd: float
    max_odd: float


STRATEGIES = (
    Strategy("conservative", "Conservadora", 0.55, 0.03, 1.30, 3.50),
    Strategy("balanced", "Equilibrada", 0.48, 0.05, 1.40, 4.00),
    Strategy("value", "Maior valor", 0.40, 0.08, 1.50, 5.00),
)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _settlement_coefficient(goals: int, line: float, selection: str) -> float:
    scaled = round(line * 4)
    normalized = scaled / 4.0
    parts = (
        (normalized,)
        if scaled % 4 in {0, 2}
        else (normalized - 0.25, normalized + 0.25)
    )
    results = []
    for part in parts:
        if selection == "over":
            results.append(1.0 if goals > part else 0.0 if goals == part else -1.0)
        elif selection == "under":
            results.append(1.0 if goals < part else 0.0 if goals == part else -1.0)
        else:
            return 0.0
    return sum(results) / len(results)


def settle_selection(
    market: Any,
    selection: Any,
    line: Any,
    odd: Any,
    home_goals: Any,
    away_goals: Any,
) -> float | None:
    market_name, choice = str(market or ""), str(selection or "")
    price = _number(odd)
    home, away = _number(home_goals), _number(away_goals)
    if price is None or price <= 1 or home is None or away is None:
        return None
    home, away = int(home), int(away)

    if market_name == "h2h" and choice in {"home", "draw", "away"}:
        won = (
            (choice == "home" and home > away)
            or (choice == "draw" and home == away)
            or (choice == "away" and home < away)
        )
        return price - 1 if won else -1.0
    if market_name == "btts" and choice in {"yes", "no"}:
        both_scored = home > 0 and away > 0
        won = both_scored if choice == "yes" else not both_scored
        return price - 1 if won else -1.0
    if market_name not in {"totals", "team_total_home", "team_total_away"}:
        return None

    line_value = _number(line)
    if line_value is None:
        return None
    goals = home + away
    if market_name == "team_total_home":
        goals = home
    elif market_name == "team_total_away":
        goals = away
    coefficient = _settlement_coefficient(goals, line_value, choice)
    return coefficient * (price - 1) if coefficient > 0 else coefficient


def _snapshot(row: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        value = json.loads(str(row.get("market_values_json") or "[]"))
    except (TypeError, json.JSONDecodeError):
        return []
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _select(
    fixtures: list[dict[str, Any]],
    strategy: Strategy,
) -> list[dict[str, Any]]:
    selected = []
    for fixture in fixtures:
        candidates = []
        for item in fixture["opportunities"]:
            probability = _number(item.get("model_probability", item.get("probability")))
            ev = _number(item.get("ev"))
            odd = _number(item.get("odd"))
            if (
                probability is None
                or ev is None
                or odd is None
                or probability < strategy.min_probability
                or ev < strategy.min_ev
                or odd < strategy.min_odd
                or odd > strategy.max_odd
            ):
                continue
            candidates.append(item)
        if candidates:
            selected.append({**fixture, "selection": max(candidates, key=lambda item: item["ev"])})
    return selected


def _performance(selections: list[dict[str, Any]]) -> dict[str, float | int | None]:
    profits = []
    for fixture in selections:
        item = fixture["selection"]
        profit = settle_selection(
            item.get("market"),
            item.get("selection"),
            item.get("line"),
            item.get("odd"),
            fixture.get("home_goals"),
            fixture.get("away_goals"),
        )
        if profit is not None:
            profits.append(profit)
    sample = len(profits)
    total_profit = sum(profits)
    return {
        "picks": sample,
        "profit_units": total_profit,
        "roi": total_profit / sample if sample else None,
    }


def evaluate_strategies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fixtures = []
    for row in rows:
        date = str(row.get("fixture_date") or "")
        home_goals = _number(row.get("home_goals"))
        away_goals = _number(row.get("away_goals"))
        opportunities = _snapshot(row)
        if date and home_goals is not None and away_goals is not None and opportunities:
            fixtures.append(
                {
                    "fixture_key": row.get("fixture_key") or row.get("id") or date,
                    "date": date,
                    "home_goals": home_goals,
                    "away_goals": away_goals,
                    "opportunities": opportunities,
                }
            )
    fixtures.sort(key=lambda item: (item["date"], str(item["fixture_key"])))

    dates = sorted({item["date"] for item in fixtures})
    if len(dates) < 2:
        return [
            {
                "strategy": strategy,
                "eligible": False,
                "reason": "São necessárias datas históricas distintas para separar desenvolvimento e teste.",
                "development": _performance([]),
                "holdout": _performance([]),
                "holdout_start": None,
            }
            for strategy in STRATEGIES
        ]

    split_date = dates[max(1, min(len(dates) - 1, int(len(dates) * 0.7)))]
    development = [item for item in fixtures if item["date"] < split_date]
    holdout = [item for item in fixtures if item["date"] >= split_date]
    reports = []
    for strategy in STRATEGIES:
        development_stats = _performance(_select(development, strategy))
        holdout_stats = _performance(_select(holdout, strategy))
        eligible = (
            development_stats["picks"] >= MIN_DEVELOPMENT_PICKS
            and holdout_stats["picks"] >= MIN_HOLDOUT_PICKS
            and development_stats["roi"] is not None
            and holdout_stats["roi"] is not None
            and development_stats["roi"] > 0
            and holdout_stats["roi"] > 0
        )
        reports.append(
            {
                "strategy": strategy,
                "eligible": eligible,
                "reason": (
                    "Passou o critério interno de ROI positivo nos dois períodos."
                    if eligible
                    else "Não passou a amostra mínima e/ou o ROI não foi positivo nos dois períodos."
                ),
                "development": development_stats,
                "holdout": holdout_stats,
                "holdout_start": split_date,
            }
        )
    return reports


def select_live_opportunities(
    opportunities: list[dict[str, Any]],
    strategy: Strategy,
) -> list[dict[str, Any]]:
    fixtures: dict[str, dict[str, Any]] = {}
    for opportunity in opportunities:
        key = str(opportunity.get("fixture_key") or "")
        if key:
            fixtures.setdefault(key, {"fixture_key": key, "opportunities": []})[
                "opportunities"
            ].append(opportunity)
    chosen = _select(list(fixtures.values()), strategy)
    return sorted(chosen, key=lambda item: (-float(item["selection"]["ev"]), item["date"] if "date" in item else ""))
