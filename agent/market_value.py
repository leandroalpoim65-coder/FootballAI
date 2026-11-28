from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ml.goal_model import expected_value, project_match_from_lambdas

LISBON = ZoneInfo("Europe/Lisbon")


def _number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _observation_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        return None
    return timestamp.astimezone(timezone.utc)


def _market_probability(
    projection: dict[str, Any], market: str, selection: str, line: float | None
) -> float | None:
    if market == "h2h" and selection in {"home", "draw", "away"}:
        return float(projection["match_result"][selection])
    if market == "btts" and selection in {"yes", "no"}:
        return float(projection["btts"][selection])
    if line is None or line < 0 or line % 1 != 0.5:
        return None
    if selection not in {"over", "under"}:
        return None
    key = f"{line:.1f}"
    if market == "totals":
        block = projection["totals"].get(key)
    elif market in {"team_total_home", "team_total_away"}:
        team = "home" if market == "team_total_home" else "away"
        block = projection["team_totals"][team].get(key)
    else:
        return None
    return float(block[selection]) if block is not None else None


def rank_market_values(
    fixtures: list[dict[str, Any]],
    forecasts: list[dict[str, Any]],
    odds: list[dict[str, Any]],
    *,
    now: datetime,
    max_age_hours: int = 24,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    if len(fixtures) != len(forecasts):
        raise ValueError("fixtures and forecasts must have the same length")
    if max_age_hours <= 0:
        raise ValueError("max_age_hours must be positive")

    now = now.astimezone(timezone.utc)
    fixture_map = {}
    summary = {"fixtures": len(fixtures), "no_history": 0, "excluded_odds": 0}
    for fixture, forecast in zip(fixtures, forecasts):
        home = _number(forecast.get("expected_home_goals"))
        away = _number(forecast.get("expected_away_goals"))
        key = fixture.get("fixture_key")
        try:
            kickoff = datetime.fromisoformat(
                f"{fixture['date']} {fixture['time']}"
            ).replace(tzinfo=LISBON).astimezone(timezone.utc)
        except (KeyError, TypeError, ValueError):
            summary["no_history"] += 1
            continue
        if not key or home is None or away is None or home <= 0 or away <= 0:
            summary["no_history"] += 1
            continue
        fixture_map[str(key)] = (
            fixture,
            kickoff,
            project_match_from_lambdas(home, away),
        )

    opportunities = []
    for row in odds:
        data = fixture_map.get(str(row.get("fixture_key") or ""))
        odd = _number(row.get("current_odd"))
        observed = _observation_time(row.get("current_observed_at"))
        if (
            data is None
            or odd is None
            or odd <= 1
            or observed is None
            or observed > now
            or now - observed > timedelta(hours=max_age_hours)
        ):
            summary["excluded_odds"] += 1
            continue
        fixture, kickoff, projection = data
        if kickoff <= now or observed >= kickoff:
            summary["excluded_odds"] += 1
            continue
        market = str(row.get("market") or "")
        selection = str(row.get("selection") or "")
        line = _number(row.get("line"))
        probability = _market_probability(projection, market, selection, line)
        if probability is None:
            summary["excluded_odds"] += 1
            continue
        opportunities.append(
            {
                "date": fixture["date"],
                "time": fixture["time"],
                "league": fixture["league"],
                "home_team": fixture["home_team"],
                "away_team": fixture["away_team"],
                "market": market,
                "selection": selection,
                "line": line,
                "probability": probability,
                "odd": odd,
                "implied_probability": 1 / odd,
                "ev": expected_value(probability, odd),
                "observed_at": observed,
                "source": row.get("current_source") or "Desconhecida",
                "bookmakers_count": row.get("current_bookmakers_count"),
            }
        )
    opportunities.sort(key=lambda item: (-item["ev"], -item["probability"]))
    return opportunities, summary
