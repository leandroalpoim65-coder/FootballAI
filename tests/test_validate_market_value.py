import pandas as pd
import pytest

import validate_market_value


def test_evaluate_compares_market_and_selects_one_positive_value_per_game(monkeypatch):
    games = pd.DataFrame(
        [
            {"home_goals": 2, "away_goals": 1, "B365H": 2.0, "B365D": 3.5,
             "B365A": 4.0, "B365>2.5": 2.0, "B365<2.5": 2.0},
            {"home_goals": 0, "away_goals": 0, "B365H": 2.0, "B365D": None,
             "B365A": 4.0, "B365>2.5": 2.0, "B365<2.5": 2.0},
        ]
    )
    forecast = {
        "model_home_win_probability": 0.6,
        "model_draw_probability": 0.25,
        "model_away_win_probability": 0.15,
        "model_o25_probability": 0.55,
        "model_u25_probability": 0.45,
    }
    monkeypatch.setattr(
        validate_market_value,
        "build_over25_support_table",
        lambda fixtures, history: pd.DataFrame([forecast, forecast]),
    )
    summary = validate_market_value.evaluate_period(games, pd.DataFrame())
    assert summary["games"] == 2
    assert summary["evaluated"] == 1
    assert summary["selections"] == 1
    assert summary["wins"] == 1
    assert summary["mean_estimated_ev"] == pytest.approx(0.2)
    assert summary["roi"] == pytest.approx(1.0)
    assert summary["model_brier_1x2"] == pytest.approx(0.245)
