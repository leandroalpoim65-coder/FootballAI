from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import groupby, product
from pathlib import Path
from statistics import mean
from typing import Any

from ml.goal_model import (
    estimate_lambdas_from_attack_defense,
    estimate_lambdas_from_features,
    project_match_from_lambdas,
)


DIVISIONS = ("E0", "E1", "E2")
REQUIRED_COLUMNS = (
    "Division",
    "MatchDate",
    "HomeTeam",
    "AwayTeam",
    "FTHome",
    "FTAway",
)
WINDOWS = (5, 10, 20)
PRIOR_STRENGTHS = (0, 5, 10)
VENUE_WEIGHTS = (0.0, 0.35, 0.65, 1.0)
GOAL_RATE_SCALES = tuple(round(0.85 + 0.025 * step, 3) for step in range(13))


@dataclass(frozen=True)
class Match:
    match_date: date
    division: str
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int


class Metrics:
    def __init__(self) -> None:
        self.count = 0
        self.correct = 0
        self.brier_1x2 = 0.0
        self.logloss_1x2 = 0.0
        self.brier_over25 = 0.0
        self.logloss_over25 = 0.0
        self.brier_btts = 0.0
        self.logloss_btts = 0.0
        self.goal_mae = 0.0
        self.predicted_over25 = 0.0
        self.actual_over25 = 0
        self.predicted_btts = 0.0
        self.actual_btts = 0

    def add(
        self,
        lambda_home: float,
        lambda_away: float,
        home_goals: int,
        away_goals: int,
    ) -> None:
        projection = project_match_from_lambdas(lambda_home, lambda_away)
        probabilities = projection["match_result"]
        actual = (
            "home"
            if home_goals > away_goals
            else "draw"
            if home_goals == away_goals
            else "away"
        )
        self.correct += int(
            max(("home", "draw", "away"), key=probabilities.__getitem__) == actual
        )
        self.brier_1x2 += sum(
            (probabilities[result] - float(result == actual)) ** 2
            for result in ("home", "draw", "away")
        )
        self.logloss_1x2 -= math.log(max(1e-15, probabilities[actual]))

        over_probability = float(projection["totals"]["2.5"]["over"])
        over_actual = int(home_goals + away_goals > 2)
        self.brier_over25 += (over_probability - over_actual) ** 2
        self.logloss_over25 -= math.log(
            max(
                1e-15,
                over_probability if over_actual else 1.0 - over_probability,
            )
        )
        self.predicted_over25 += over_probability
        self.actual_over25 += over_actual

        btts_probability = float(projection["btts"]["yes"])
        btts_actual = int(home_goals > 0 and away_goals > 0)
        self.brier_btts += (btts_probability - btts_actual) ** 2
        self.logloss_btts -= math.log(
            max(
                1e-15,
                btts_probability if btts_actual else 1.0 - btts_probability,
            )
        )
        self.predicted_btts += btts_probability
        self.actual_btts += btts_actual
        self.goal_mae += (
            abs(lambda_home - home_goals) + abs(lambda_away - away_goals)
        ) / 2.0
        self.count += 1

    def report(self) -> dict[str, int | float | None]:
        if not self.count:
            return {
                "matches": 0,
                "accuracy_1x2": None,
                "brier_1x2": None,
                "logloss_1x2": None,
                "brier_over25": None,
                "logloss_over25": None,
                "brier_btts": None,
                "logloss_btts": None,
                "goal_mae": None,
                "over25_calibration_gap_pp": None,
                "btts_calibration_gap_pp": None,
            }
        n = self.count
        return {
            "matches": n,
            "accuracy_1x2": self.correct / n,
            "brier_1x2": self.brier_1x2 / n,
            "logloss_1x2": self.logloss_1x2 / n,
            "brier_over25": self.brier_over25 / n,
            "logloss_over25": self.logloss_over25 / n,
            "brier_btts": self.brier_btts / n,
            "logloss_btts": self.logloss_btts / n,
            "goal_mae": self.goal_mae / n,
            "over25_calibration_gap_pp": (
                self.predicted_over25 / n - self.actual_over25 / n
            )
            * 100.0,
            "btts_calibration_gap_pp": (
                self.predicted_btts / n - self.actual_btts / n
            )
            * 100.0,
        }


def load_matches(path: Path) -> list[Match]:
    matches = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV sem colunas necessárias: {', '.join(sorted(missing))}")
        for row in reader:
            division = str(row.get("Division") or "").strip()
            if division not in DIVISIONS:
                continue
            try:
                match_date = date.fromisoformat(str(row["MatchDate"]).strip())
                home_goals = int(float(row["FTHome"]))
                away_goals = int(float(row["FTAway"]))
            except (TypeError, ValueError):
                continue
            home_team = str(row.get("HomeTeam") or "").strip()
            away_team = str(row.get("AwayTeam") or "").strip()
            if not home_team or not away_team or min(home_goals, away_goals) < 0:
                continue
            matches.append(
                Match(
                    match_date,
                    division,
                    home_team,
                    away_team,
                    home_goals,
                    away_goals,
                )
            )
    return sorted(matches, key=lambda match: match.match_date)


def current_model_rates(
    league_history: list[tuple[int, int]],
    home_history: list[tuple[int, int, str]],
    away_history: list[tuple[int, int, str]],
    home_at_home_history: list[tuple[int, int]],
    away_away_history: list[tuple[int, int]],
) -> tuple[float, float] | None:
    league = league_history[-50:]
    home_form, away_form = home_history[-5:], away_history[-5:]
    home_venue, away_venue = home_at_home_history[-5:], away_away_history[-5:]
    if len(league) < 10 or min(len(home_form), len(away_form), len(home_venue), len(away_venue)) < 3:
        return None
    features = {
        "home_avg_scored_5": mean(item[0] for item in home_form),
        "home_avg_conceded_5": mean(item[1] for item in home_form),
        "away_avg_scored_5": mean(item[0] for item in away_form),
        "away_avg_conceded_5": mean(item[1] for item in away_form),
        "home_home_avg_scored_5": mean(item[0] for item in home_venue),
        "home_home_avg_conceded_5": mean(item[1] for item in home_venue),
        "away_away_avg_scored_5": mean(item[0] for item in away_venue),
        "away_away_avg_conceded_5": mean(item[1] for item in away_venue),
    }
    return estimate_lambdas_from_features(
        features,
        league_home_avg=mean(item[0] for item in league),
        league_away_avg=mean(item[1] for item in league),
    )


def candidate_rates(
    league_history: list[tuple[int, int]],
    home_history: list[tuple[int, int, str]],
    away_history: list[tuple[int, int, str]],
    home_at_home_history: list[tuple[int, int]],
    away_away_history: list[tuple[int, int]],
    *,
    window: int,
    prior_strength: int,
    venue_weight: float,
    goal_scale: float = 1.0,
) -> tuple[float, float] | None:
    league = league_history[-50:]
    home_all, away_all = home_history[-window:], away_history[-window:]
    home_at_home = home_at_home_history[-window:]
    away_away = away_away_history[-window:]
    if len(league) < 10 or min(
        len(home_all), len(away_all), len(home_at_home), len(away_away)
    ) < 3:
        return None
    league_home = mean(item[0] for item in league)
    league_away = mean(item[1] for item in league)

    def smoothed_rate(
        rows: list[tuple[int, int, str]],
        position: int,
        baseline: float,
    ) -> float:
        return (
            sum(item[position] for item in rows) + prior_strength * baseline
        ) / (len(rows) + prior_strength)

    features = {
        "home_attack_overall": smoothed_rate(home_all, 0, league_home),
        "home_defense_overall": smoothed_rate(home_all, 1, league_away),
        "away_attack_overall": smoothed_rate(away_all, 0, league_away),
        "away_defense_overall": smoothed_rate(away_all, 1, league_home),
        "home_attack_at_home": smoothed_rate(home_at_home, 0, league_home),
        "home_defense_at_home": smoothed_rate(home_at_home, 1, league_away),
        "away_attack_away": smoothed_rate(away_away, 0, league_away),
        "away_defense_away": smoothed_rate(away_away, 1, league_home),
    }
    return estimate_lambdas_from_attack_defense(
        features,
        league_home_avg=league_home,
        league_away_avg=league_away,
        venue_weight=venue_weight,
        goal_scale=goal_scale,
    )


def _period(match_date: date, evaluation_start: date, holdout_start: date) -> str | None:
    if match_date < evaluation_start:
        return None
    return "development" if match_date < holdout_start else "holdout"


def _composite(metrics: dict[str, Any]) -> float:
    return (
        0.5 * float(metrics["brier_1x2"])
        + 0.25 * float(metrics["brier_over25"])
        + 0.25 * float(metrics["brier_btts"])
    )


def _calibrate_goal_scale(
    matches: list[Match],
    parameters: dict[str, Any],
    *,
    evaluation_start: date,
    holdout_start: date,
) -> tuple[
    dict[str, Any],
    dict[tuple[float, str, str], Metrics],
    list[dict[str, Any]],
]:
    accumulators: dict[tuple[float, str, str], Metrics] = defaultdict(Metrics)
    league_history: dict[str, list[tuple[int, int]]] = defaultdict(list)
    team_history: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    venue_history: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    for match_date, grouped in groupby(matches, key=lambda match: match.match_date):
        day = list(grouped)
        period = _period(match_date, evaluation_start, holdout_start)
        for match in day:
            if period is None:
                continue
            division, home, away = match.division, match.home_team, match.away_team
            home_history = team_history[(division, home)]
            away_history = team_history[(division, away)]
            home_at_home_history = venue_history[(division, home, "H")]
            away_away_history = venue_history[(division, away, "A")]
            if current_model_rates(
                league_history[division],
                home_history,
                away_history,
                home_at_home_history,
                away_away_history,
            ) is None:
                continue
            for scale in GOAL_RATE_SCALES:
                rates = candidate_rates(
                    league_history[division],
                    home_history,
                    away_history,
                    home_at_home_history,
                    away_away_history,
                    window=int(parameters["window"]),
                    prior_strength=int(parameters["prior_strength"]),
                    venue_weight=float(parameters["venue_weight"]),
                    goal_scale=scale,
                )
                if rates is None:
                    continue
                accumulators[(scale, period, "all")].add(
                    *rates, match.home_goals, match.away_goals
                )
                accumulators[(scale, period, division)].add(
                    *rates, match.home_goals, match.away_goals
                )
        for match in day:
            division = match.division
            league_history[division].append((match.home_goals, match.away_goals))
            team_history[(division, match.home_team)].append(
                (match.home_goals, match.away_goals, "H")
            )
            team_history[(division, match.away_team)].append(
                (match.away_goals, match.home_goals, "A")
            )
            venue_history[(division, match.home_team, "H")].append(
                (match.home_goals, match.away_goals)
            )
            venue_history[(division, match.away_team, "A")].append(
                (match.away_goals, match.home_goals)
            )

    scale_reports = []
    for scale in GOAL_RATE_SCALES:
        development = accumulators[(scale, "development", "all")].report()
        holdout = accumulators[(scale, "holdout", "all")].report()
        if development["matches"] and holdout["matches"]:
            scale_reports.append(
                {
                    "goal_rate_scale": scale,
                    "development_composite_brier": _composite(development),
                    "development": development,
                    "holdout": holdout,
                }
            )
    scale_reports.sort(
        key=lambda item: (
            item["development_composite_brier"],
            item["goal_rate_scale"],
        )
    )
    if not scale_reports:
        raise ValueError("Não há jogos suficientes para calibrar a escala de golos.")
    return scale_reports[0], accumulators, scale_reports


def run_research(
    matches: list[Match],
    *,
    evaluation_start: date = date(2022, 7, 1),
    holdout_start: date = date(2025, 7, 1),
) -> dict[str, Any]:
    if evaluation_start >= holdout_start:
        raise ValueError("O início da avaliação tem de preceder o holdout.")
    candidates = [
        (window, prior_strength, venue_weight)
        for window, prior_strength, venue_weight in product(
            WINDOWS, PRIOR_STRENGTHS, VENUE_WEIGHTS
        )
    ]
    accumulators: dict[tuple[str, str, str], Metrics] = defaultdict(Metrics)
    league_history: dict[str, list[tuple[int, int]]] = defaultdict(list)
    team_history: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    venue_history: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    evaluation_matches = 0

    for match_date, grouped in groupby(matches, key=lambda match: match.match_date):
        day = list(grouped)
        period = _period(match_date, evaluation_start, holdout_start)
        for match in day:
            division, home, away = match.division, match.home_team, match.away_team
            home_history = team_history[(division, home)]
            away_history = team_history[(division, away)]
            home_at_home_history = venue_history[(division, home, "H")]
            away_away_history = venue_history[(division, away, "A")]
            if period is None:
                continue
            current_rates = current_model_rates(
                league_history[division],
                home_history,
                away_history,
                home_at_home_history,
                away_away_history,
            )
            if current_rates is None:
                continue
            evaluation_matches += 1
            current_name = "existing_poisson"
            current_metrics = accumulators[(current_name, period, "all")]
            current_metrics.add(
                *current_rates, match.home_goals, match.away_goals
            )
            accumulators[(current_name, period, division)].add(
                *current_rates, match.home_goals, match.away_goals
            )

            league = league_history[division][-50:]
            league_rates = (
                mean(item[0] for item in league),
                mean(item[1] for item in league),
            )
            league_name = "league_average"
            accumulators[(league_name, period, "all")].add(
                *league_rates, match.home_goals, match.away_goals
            )
            accumulators[(league_name, period, division)].add(
                *league_rates, match.home_goals, match.away_goals
            )
            for window, prior_strength, venue_weight in candidates:
                rates = candidate_rates(
                    league_history[division],
                    home_history,
                    away_history,
                    home_at_home_history,
                    away_away_history,
                    window=window,
                    prior_strength=prior_strength,
                    venue_weight=venue_weight,
                )
                if rates is None:
                    continue
                name = (
                    f"attack_defense_w{window}_prior{prior_strength}_"
                    f"venue{venue_weight:g}"
                )
                accumulators[(name, period, "all")].add(
                    *rates, match.home_goals, match.away_goals
                )
                accumulators[(name, period, division)].add(
                    *rates, match.home_goals, match.away_goals
                )
        for match in day:
            division = match.division
            league_history[division].append((match.home_goals, match.away_goals))
            team_history[(division, match.home_team)].append(
                (match.home_goals, match.away_goals, "H")
            )
            team_history[(division, match.away_team)].append(
                (match.away_goals, match.home_goals, "A")
            )
            venue_history[(division, match.home_team, "H")].append(
                (match.home_goals, match.away_goals)
            )
            venue_history[(division, match.away_team, "A")].append(
                (match.away_goals, match.home_goals)
            )

    def report_for(model: str, period: str, division: str = "all") -> dict[str, Any]:
        return accumulators[(model, period, division)].report()

    candidate_reports = []
    for window, prior_strength, venue_weight in candidates:
        name = f"attack_defense_w{window}_prior{prior_strength}_venue{venue_weight:g}"
        development = report_for(name, "development")
        holdout = report_for(name, "holdout")
        if development["matches"] and holdout["matches"]:
            candidate_reports.append(
                {
                    "model": name,
                    "window": window,
                    "prior_strength": prior_strength,
                    "venue_weight": venue_weight,
                    "development_composite_brier": _composite(development),
                    "development": development,
                    "holdout": holdout,
                }
            )
    candidate_reports.sort(
        key=lambda item: (item["development_composite_brier"], item["model"])
    )
    if not candidate_reports:
        raise ValueError("Não há jogos suficientes para comparar modelos e holdout.")
    best = candidate_reports[0]
    calibrated, calibrated_metrics, scale_reports = _calibrate_goal_scale(
        matches,
        best,
        evaluation_start=evaluation_start,
        holdout_start=holdout_start,
    )
    best["base_model"] = best["model"]
    best["goal_rate_scale"] = calibrated["goal_rate_scale"]
    best["development_composite_brier"] = calibrated["development_composite_brier"]
    best["development"] = calibrated["development"]
    best["holdout"] = calibrated["holdout"]
    best_by_league = {
        division: {
            "existing_poisson": {
                "development": report_for("existing_poisson", "development", division),
                "holdout": report_for("existing_poisson", "holdout", division),
            },
            "new_model": {
                "development": calibrated_metrics[
                    (best["goal_rate_scale"], "development", division)
                ].report(),
                "holdout": calibrated_metrics[
                    (best["goal_rate_scale"], "holdout", division)
                ].report(),
            },
        }
        for division in DIVISIONS
    }
    return {
        "method": {
            "data_used": list(REQUIRED_COLUMNS),
            "odds_or_external_features_used": False,
            "evaluation_start": evaluation_start.isoformat(),
            "holdout_start": holdout_start.isoformat(),
            "temporal_rule": "All matches on the same date are predicted before any result from that date is added.",
            "candidate_selection": (
                "Select structure by lowest development composite Brier, then calibrate one "
                "global goal-rate scale on development: 0.5*1X2 + 0.25*Over2.5 + 0.25*BTTS."
            ),
            "candidates_tested": len(candidates),
            "goal_rate_scales_tested": len(GOAL_RATE_SCALES),
        },
        "evaluated_matches": evaluation_matches,
        "existing_model": {
            "development": report_for("existing_poisson", "development"),
            "holdout": report_for("existing_poisson", "holdout"),
        },
        "league_average_baseline": {
            "development": report_for("league_average", "development"),
            "holdout": report_for("league_average", "holdout"),
        },
        "selected_model": best,
        "top_candidates": candidate_reports[:5],
        "goal_rate_calibration": {
            "selected_scale": calibrated["goal_rate_scale"],
            "development_composite_brier": calibrated["development_composite_brier"],
            "candidates": scale_reports,
        },
        "by_league": best_by_league,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Walk-forward comparison of goal models using match results only."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Results CSV; only six result fields are read.")
    parser.add_argument("--start", default="2022-07-01", help="First evaluation date (YYYY-MM-DD).")
    parser.add_argument("--holdout", default="2025-07-01", help="Chronological holdout start date.")
    args = parser.parse_args()
    report = run_research(
        load_matches(args.csv),
        evaluation_start=date.fromisoformat(args.start),
        holdout_start=date.fromisoformat(args.holdout),
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
