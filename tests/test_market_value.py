from datetime import datetime, timezone

import pytest

from agent.market_value import rank_market_values, select_research_candidates
from ml.goal_model import project_match_from_lambdas

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
FIXTURE = {
    "fixture_key": "fixture",
    "date": "2026-11-28",
    "time": "15:00",
    "league": "League",
    "home_team": "Home",
    "away_team": "Away",
}
FORECAST = {"expected_home_goals": 1.8, "expected_away_goals": 1.0}


def odd(market, selection, line, price, observed="2026-11-28T11:00:00+00:00"):
    return {
        "fixture_key": "fixture",
        "market": market,
        "selection": selection,
        "line": line,
        "current_odd": price,
        "current_observed_at": observed,
        "current_source": "test feed",
    }


def test_ranks_value_from_actual_probability_and_current_odd():
    rows = [
        odd("h2h", "home", -1, 1.1),
        odd("btts", "no", -1, 3.5),
        odd("totals", "under", 2.5, 2.2),
        odd("team_total_away", "over", 0.5, 2.0),
    ]
    results, summary = rank_market_values([FIXTURE], [FORECAST], rows, now=NOW)
    projection = project_match_from_lambdas(1.8, 1.0)
    assert len(results) == 4
    assert summary["excluded_odds"] == 0
    assert [row["ev"] for row in results] == sorted(
        [row["ev"] for row in results], reverse=True
    )
    btts_no = next(row for row in results if row["market"] == "btts")
    assert btts_no["probability"] == pytest.approx(projection["btts"]["no"])
    assert btts_no["implied_probability"] == pytest.approx(1 / 3.5)
    assert btts_no["ev"] == pytest.approx(projection["btts"]["no"] * 3.5 - 1)
    team_total = next(row for row in results if row["market"] == "team_total_away")
    assert team_total["probability"] == pytest.approx(
        projection["team_totals"]["away"]["0.5"]["over"]
    )


def test_excludes_stale_future_invalid_and_asian_prices():
    rows = [
        odd("h2h", "home", -1, 2, "2026-11-27T11:59:00+00:00"),
        odd("h2h", "home", -1, 2, "2026-11-28T12:01:00+00:00"),
        odd("h2h", "home", -1, float("inf")),
        odd("h2h", "home", -1, 2, "2026-11-28T11:00:00"),
        odd("totals", "over", 2.25, 2),
        odd("totals", "over", 2.0, 2),
        odd("totals", "under", 3.5, 2, "2026-11-27T12:00:00Z"),
    ]
    results, summary = rank_market_values([FIXTURE], [FORECAST], rows, now=NOW)
    assert len(results) == 1
    assert results[0]["line"] == 3.5
    assert summary["excluded_odds"] == 6


def test_excludes_missing_history_and_started_fixtures():
    results, summary = rank_market_values(
        [FIXTURE], [{"expected_home_goals": None}], [odd("h2h", "home", -1, 2)], now=NOW
    )
    assert results == []
    assert summary["no_history"] == 1
    results, summary = rank_market_values(
        [{**FIXTURE, "time": "11:00"}], [FORECAST], [odd("h2h", "home", -1, 2)], now=NOW
    )
    assert results == []
    assert summary["excluded_odds"] == 1


def test_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        rank_market_values([FIXTURE], [], [], now=NOW)


def test_research_strategy_requires_all_markets_and_selects_one_eligible_market():
    rows = [
        odd("h2h", "home", -1, 2.0),
        odd("h2h", "draw", -1, 3.2),
        odd("h2h", "away", -1, 8.0),
        odd("totals", "over", 2.5, 2.0),
        odd("totals", "under", 2.5, 2.0),
    ]
    opportunities, _ = rank_market_values([FIXTURE], [FORECAST], rows, now=NOW)
    chosen = select_research_candidates(opportunities)
    eligible = [row for row in opportunities if row["odd"] <= 5 and row["ev"] > 0]
    assert len(chosen) == 1
    assert chosen[0]["ev"] == max(row["ev"] for row in eligible)
    assert chosen[0]["odd"] <= 5
    assert select_research_candidates(opportunities[:-1]) == []


def test_research_strategy_requires_positive_expected_value():
    rows = [
        odd("h2h", "home", -1, 1.01),
        odd("h2h", "draw", -1, 1.01),
        odd("h2h", "away", -1, 1.01),
        odd("totals", "over", 2.5, 1.01),
        odd("totals", "under", 2.5, 1.01),
    ]
    opportunities, _ = rank_market_values([FIXTURE], [FORECAST], rows, now=NOW)
    assert select_research_candidates(opportunities) == []
