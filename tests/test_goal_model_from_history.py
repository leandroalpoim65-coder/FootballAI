import pytest

from ml.goal_model import estimate_lambdas_from_attack_defense


FEATURES = {
    "home_attack_overall": 1.5,
    "home_defense_overall": 1.1,
    "away_attack_overall": 1.1,
    "away_defense_overall": 1.5,
    "home_attack_at_home": 1.5,
    "home_defense_at_home": 1.1,
    "away_attack_away": 1.1,
    "away_defense_away": 1.5,
}


def test_league_average_attack_and_defense_reproduce_league_goal_rates():
    home, away = estimate_lambdas_from_attack_defense(
        FEATURES,
        league_home_avg=1.5,
        league_away_avg=1.1,
    )

    assert home == pytest.approx(1.5)
    assert away == pytest.approx(1.1)


def test_stronger_home_attack_increases_home_goal_rate():
    baseline = estimate_lambdas_from_attack_defense(
        FEATURES,
        league_home_avg=1.5,
        league_away_avg=1.1,
    )
    stronger_home = estimate_lambdas_from_attack_defense(
        {**FEATURES, "home_attack_at_home": 2.4},
        league_home_avg=1.5,
        league_away_avg=1.1,
    )

    assert stronger_home[0] > baseline[0]
    assert stronger_home[1] == pytest.approx(baseline[1])


def test_goal_scale_adjusts_both_rates_proportionally():
    home, away = estimate_lambdas_from_attack_defense(
        FEATURES,
        league_home_avg=1.5,
        league_away_avg=1.1,
        goal_scale=1.05,
    )

    assert home == pytest.approx(1.575)
    assert away == pytest.approx(1.155)


def test_rejects_nonfinite_rates_and_invalid_venue_weight():
    with pytest.raises(ValueError):
        estimate_lambdas_from_attack_defense(
            {**FEATURES, "home_attack_overall": float("inf")},
            league_home_avg=1.5,
            league_away_avg=1.1,
        )
    with pytest.raises(ValueError):
        estimate_lambdas_from_attack_defense(
            FEATURES,
            league_home_avg=1.5,
            league_away_avg=1.1,
            venue_weight=1.1,
        )

