import json
from datetime import datetime, timezone

import pytest

from agent.market_value import rank_market_values
from agent.strategy_advisor import (
    STRATEGIES,
    evaluate_strategies,
    select_live_opportunities,
    settle_selection,
)


def _historical_fixture(day, index):
    return {
        "fixture_key": f"{day}-{index}",
        "fixture_date": f"2025-01-{day:02d}",
        "market_values_json": json.dumps(
            [
                {
                    "market": "h2h",
                    "selection": "home",
                    "line": None,
                    "odd": 1.8,
                    "model_probability": 0.8,
                    "ev": 0.15,
                }
            ]
        ),
        "home_goals": 2,
        "away_goals": 0,
    }


def test_evaluates_strategies_with_date_ordered_holdout_and_one_pick_per_match():
    rows = [_historical_fixture(day, index) for day in range(1, 11) for index in range(10)]
    reports = evaluate_strategies(rows)

    assert len(reports) == len(STRATEGIES)
    assert all(report["development"]["picks"] == 70 for report in reports)
    assert all(report["holdout"]["picks"] == 30 for report in reports)
    assert all(report["eligible"] for report in reports)
    assert all(report["development"]["roi"] == pytest.approx(0.8) for report in reports)
    assert all(report["holdout"]["roi"] == pytest.approx(0.8) for report in reports)


def test_rejects_strategy_when_holdout_roi_is_not_positive():
    rows = [_historical_fixture(day, index) for day in range(1, 11) for index in range(10)]
    for row in rows:
        if row["fixture_date"] >= "2025-01-08":
            row["home_goals"] = 0
            row["away_goals"] = 1

    assert not any(report["eligible"] for report in evaluate_strategies(rows))


def test_settles_asian_quarter_line_and_rejects_invalid_odds():
    assert settle_selection("totals", "over", 2.25, 2.0, 2, 0) == pytest.approx(-0.5)
    assert settle_selection("totals", "over", 2.25, 2.0, 3, 0) == pytest.approx(1.0)
    assert settle_selection("h2h", "home", None, 1.0, 2, 0) is None


def test_live_strategy_selects_best_market_once_per_fixture():
    strategy = STRATEGIES[0]
    opportunities = [
        {"fixture_key": "one", "market": "h2h", "selection": "home", "line": None,
         "odd": 2.0, "probability": 0.7, "ev": 0.4},
        {"fixture_key": "one", "market": "btts", "selection": "yes", "line": None,
         "odd": 2.0, "probability": 0.7, "ev": 0.5},
        {"fixture_key": "two", "market": "h2h", "selection": "draw", "line": None,
         "odd": 2.0, "probability": 0.7, "ev": 0.1},
    ]

    selected = select_live_opportunities(opportunities, strategy)

    assert len(selected) == 2
    assert len({item["fixture_key"] for item in selected}) == 2
    assert next(item for item in selected if item["fixture_key"] == "one")[
        "selection"
    ]["market"] == "btts"


def test_market_analysis_and_strategy_advisor_work_together_end_to_end():
    history = []
    for day in range(1, 11):
        fixture_date = f"2025-01-{day:02d}"
        now = datetime.fromisoformat(f"{fixture_date}T12:00:00+00:00")
        for index in range(10):
            fixture = {
                "fixture_key": f"history-{day}-{index}",
                "date": fixture_date,
                "time": "15:00",
                "league": "Test",
                "home_team": f"Home {index}",
                "away_team": f"Away {index}",
            }
            opportunities, summary = rank_market_values(
                [fixture],
                [{"expected_home_goals": 3.0, "expected_away_goals": 0.5}],
                [{
                    "fixture_key": fixture["fixture_key"],
                    "market": "h2h",
                    "selection": "home",
                    "line": -1,
                    "current_odd": 2.0,
                    "current_observed_at": f"{fixture_date}T11:00:00+00:00",
                }],
                now=now,
            )
            assert summary["excluded_odds"] == 0
            history.append({
                "fixture_key": fixture["fixture_key"],
                "fixture_date": fixture_date,
                "market_values_json": json.dumps(opportunities, default=str),
                "home_goals": 2,
                "away_goals": 0,
            })

    reports = evaluate_strategies(history)
    promoted = next(report for report in reports if report["eligible"])
    current_fixture = {
        "fixture_key": "current",
        "date": "2026-11-28",
        "time": "15:00",
        "league": "Test",
        "home_team": "Home",
        "away_team": "Away",
    }
    current, _ = rank_market_values(
        [current_fixture],
        [{"expected_home_goals": 3.0, "expected_away_goals": 0.5}],
        [{
            "fixture_key": "current",
            "market": "h2h",
            "selection": "home",
            "line": -1,
            "current_odd": 2.0,
            "current_observed_at": "2026-11-28T11:00:00+00:00",
        }],
        now=datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc),
    )
    selected = select_live_opportunities(current, promoted["strategy"])

    assert len(selected) == 1
    assert selected[0]["selection"]["fixture_key"] == "current"
    assert selected[0]["selection"]["market"] == "h2h"
