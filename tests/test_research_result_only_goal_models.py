from datetime import date, timedelta

from research_result_only_goal_models import Match, run_research


def test_goal_scale_calibration_selects_lowest_development_composite():
    first_date = date(2024, 1, 1)
    matches = [
        Match(
            match_date=first_date + timedelta(days=index),
            division="E0",
            home_team="Home",
            away_team="Away",
            home_goals=2 if index % 3 == 0 else 1,
            away_goals=1 if index % 2 == 0 else 0,
        )
        for index in range(25)
    ]

    report = run_research(
        matches,
        evaluation_start=first_date,
        holdout_start=first_date + timedelta(days=14),
    )

    calibration = report["goal_rate_calibration"]
    selected = min(
        calibration["candidates"],
        key=lambda item: (
            item["development_composite_brier"],
            item["goal_rate_scale"],
        ),
    )
    assert len(calibration["candidates"]) == 13
    assert calibration["selected_scale"] == selected["goal_rate_scale"]
    assert report["selected_model"]["goal_rate_scale"] == selected["goal_rate_scale"]
