from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.goal_model import (
    PRODUCTION_GOAL_SCALE,
    estimate_lambdas_from_attack_defense,
    project_match_from_lambdas,
)
from ml.paper_trade import DIVISION_LEAGUE_MAP, normalize_league, normalize_team

MIN_TEAM_HISTORY = 3
MIN_LEAGUE_HISTORY = 10
MODEL_TEAM_WINDOW = 20
OVER_LEAN_THRESHOLD = 0.58
UNDER_LEAN_THRESHOLD = 0.42


def build_over25_support_table(
    upcoming: pd.DataFrame,
    historical: pd.DataFrame,
    *,
    team_window: int = 5,
    league_window: int = 50,
) -> pd.DataFrame:
    if upcoming.empty:
        return pd.DataFrame()

    required = {"date", "league", "home_team", "away_team", "home_goals", "away_goals"}
    missing = required - set(historical.columns)
    if missing:
        raise ValueError(f"Historical matches are missing columns: {', '.join(sorted(missing))}")

    history = historical.copy()
    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    history["home_goals"] = pd.to_numeric(history["home_goals"], errors="coerce")
    history["away_goals"] = pd.to_numeric(history["away_goals"], errors="coerce")
    history = history.dropna(subset=["date", "home_goals", "away_goals"]).copy()
    history["total_goals"] = history["home_goals"] + history["away_goals"]
    history["over25"] = history["total_goals"] > 2.5
    history["canonical_league"] = history["league"].map(_canonical_league)
    history["league_key"] = history["canonical_league"].str.casefold()
    history["home_key"] = [
        _canonical_team(league, team).casefold()
        for league, team in zip(
            history["canonical_league"],
            history["home_team"],
        )
    ]
    history["away_key"] = [
        _canonical_team(league, team).casefold()
        for league, team in zip(
            history["canonical_league"],
            history["away_team"],
        )
    ]

    output = []
    for _, fixture in upcoming.iterrows():
        fixture_date = pd.to_datetime(fixture.get("date"), errors="coerce")
        canonical_league = _canonical_league(fixture.get("league"))
        league_key = canonical_league.casefold()
        home_key = _canonical_team(
            canonical_league,
            fixture.get("home_team"),
        ).casefold()
        away_key = _canonical_team(
            canonical_league,
            fixture.get("away_team"),
        ).casefold()
        prior = history.loc[
            (history["date"] < fixture_date)
            & (history["league_key"] == league_key)
        ]
        home_last = (
            prior.loc[prior["home_key"] == home_key]
            .sort_values("date", ascending=False)
            .head(team_window)
        )
        away_last = (
            prior.loc[prior["away_key"] == away_key]
            .sort_values("date", ascending=False)
            .head(team_window)
        )
        home_form = _team_form(prior, home_key, team_window)
        away_form = _team_form(prior, away_key, team_window)
        model_home_form = _team_form(prior, home_key, MODEL_TEAM_WINDOW)
        model_away_form = _team_form(prior, away_key, MODEL_TEAM_WINDOW)
        model_home_venue = _venue_matches(
            prior, home_key, "home", MODEL_TEAM_WINDOW
        )
        model_away_venue = _venue_matches(
            prior, away_key, "away", MODEL_TEAM_WINDOW
        )
        league_last = prior.sort_values("date", ascending=False).head(league_window)

        over_open = _valid_odd(fixture.get("odd_over25_current")) or _valid_odd(
            fixture.get("odd_over25_open")
        )
        under_open = _valid_odd(fixture.get("odd_under25_current")) or _valid_odd(
            fixture.get("odd_under25_open")
        )
        market_probability = None
        if over_open and under_open:
            implied_over = 1.0 / over_open
            implied_under = 1.0 / under_open
            market_probability = implied_over / (implied_over + implied_under)

        preview = _build_goal_preview(
            home_form=model_home_form,
            away_form=model_away_form,
            home_venue=model_home_venue,
            away_venue=model_away_venue,
            league_matches=league_last,
        )
        latest_league_match = league_last["date"].max() if not league_last.empty else None
        history_age_days = (
            int((fixture_date.normalize() - latest_league_match.normalize()).days)
            if latest_league_match is not None and pd.notna(fixture_date)
            else None
        )
        output.append(
            {
                "date": fixture.get("date"),
                "time": fixture.get("time"),
                "league": fixture.get("league"),
                "home_team": fixture.get("home_team"),
                "away_team": fixture.get("away_team"),
                "home_o25_rate": _rate(home_last),
                "model_home_form_sample": model_home_form["sample"],
                "home_sample": len(home_last),
                "model_home_venue_sample": len(model_home_venue),
                "home_form_scored": home_form["scored"],
                "home_form_conceded": home_form["conceded"],
                "home_form_sample": home_form["sample"],
                "home_venue_scored": _average(home_last, "home_goals"),
                "home_venue_conceded": _average(home_last, "away_goals"),
                "home_avg_total_goals": _average(home_last, "total_goals"),
                "away_o25_rate": _rate(away_last),
                "model_away_form_sample": model_away_form["sample"],
                "away_sample": len(away_last),
                "model_away_venue_sample": len(model_away_venue),
                "away_form_scored": away_form["scored"],
                "away_form_conceded": away_form["conceded"],
                "away_form_sample": away_form["sample"],
                "away_venue_scored": _average(away_last, "away_goals"),
                "away_venue_conceded": _average(away_last, "home_goals"),
                "away_avg_total_goals": _average(away_last, "total_goals"),
                "league_o25_rate": _rate(league_last),
                "league_sample": len(league_last),
                "league_history_latest_date": (
                    latest_league_match.strftime("%Y-%m-%d")
                    if latest_league_match is not None
                    else None
                ),
                "league_history_age_days": history_age_days,
                "market_o25_probability": market_probability,
                "model_o25_edge_pp": (
                    (preview["model_o25_probability"] - market_probability) * 100.0
                    if preview["model_o25_probability"] is not None
                    and market_probability is not None
                    else None
                ),
                **preview,
            }
        )

    return pd.DataFrame(output)


def _canonical_league(value: object) -> str:
    if value is not None and not pd.isna(value):
        division = str(value).strip().upper()
        if division in DIVISION_LEAGUE_MAP:
            return DIVISION_LEAGUE_MAP[division]
    normalized = normalize_league(value)
    if normalized is not None:
        return str(normalized).strip()
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _canonical_team(league: str, value: object) -> str:
    normalized = normalize_team(league, value)
    if normalized is not None:
        return str(normalized).strip()
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def probability_commentary(label: str, probability: object) -> str:
    try:
        value = float(probability)
    except (TypeError, ValueError):
        return f"{label}: sem estimativa disponível."
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return f"{label}: sem estimativa disponível."
    if value > 0.5:
        interpretation = "o modelo estima que é mais provável acontecer do que não"
    elif value < 0.5:
        interpretation = "o modelo estima que é menos provável acontecer do que não"
    else:
        interpretation = "o modelo estima hipóteses equilibradas entre acontecer e não acontecer"
    return f"{label}: {value:.1%}; {interpretation}."


def probability_comparison_commentary(model_probability: object, implied_probability: object) -> str:
    try:
        model_value = float(model_probability)
        implied_value = float(implied_probability)
    except (TypeError, ValueError):
        return "Sem comparação de probabilidades disponível."
    if not math.isfinite(model_value) or not math.isfinite(implied_value):
        return "Sem comparação de probabilidades disponível."
    difference = (model_value - implied_value) * 100.0
    direction = "acima" if difference > 0 else "abaixo" if difference < 0 else "igual à"
    return (
        f"Modelo {abs(difference):.1f} pp {direction} à probabilidade implícita "
        "da odd; a diferença não comprova valor."
    )


def _team_form(
    prior: pd.DataFrame,
    team_key: str,
    window: int,
) -> dict[str, float | int | None]:
    at_home = prior.loc[prior["home_key"] == team_key].copy()
    at_home["team_scored"] = at_home["home_goals"]
    at_home["team_conceded"] = at_home["away_goals"]

    away = prior.loc[prior["away_key"] == team_key].copy()
    away["team_scored"] = away["away_goals"]
    away["team_conceded"] = away["home_goals"]

    recent = (
        pd.concat([at_home, away], ignore_index=True)
        .sort_values("date", ascending=False)
        .head(window)
    )
    if recent.empty:
        return {"scored": None, "conceded": None, "sample": 0}
    return {
        "scored": float(recent["team_scored"].mean()),
        "conceded": float(recent["team_conceded"].mean()),
        "sample": len(recent),
    }


def _venue_matches(
    history: pd.DataFrame,
    team_key: str,
    venue: str,
    window: int,
) -> pd.DataFrame:
    if venue == "home":
        matches = history.loc[history["home_key"] == team_key]
    else:
        matches = history.loc[history["away_key"] == team_key]
    return matches.sort_values("date", ascending=False).head(window)


def _build_goal_preview(
    *,
    home_form: dict[str, float | int | None],
    away_form: dict[str, float | int | None],
    home_venue: pd.DataFrame,
    away_venue: pd.DataFrame,
    league_matches: pd.DataFrame,
) -> dict[str, float | str | None]:
    missing = {
        "expected_home_goals": None,
        "expected_away_goals": None,
        "most_likely_score": None,
        "model_o25_probability": None,
        "model_btts_probability": None,
        "model_btts_no_probability": None,
        "model_home_win_probability": None,
        "model_draw_probability": None,
        "model_away_win_probability": None,
        "model_double_chance_1x_probability": None,
        "model_double_chance_12_probability": None,
        "model_double_chance_x2_probability": None,
        **{
            f"model_{side}{line.replace('.', '')}_probability": None
            for side in ("o", "u")
            for line in ("0.5", "1.5", "2.5", "3.5", "4.5")
        },
        **{
            f"model_{team}_o{line.replace('.', '')}_probability": None
            for team in ("home", "away")
            for line in ("0.5", "1.5")
        },
        "stats_suggestion": "More pre-match history needed",
    }
    if (
        min(
            int(home_form["sample"] or 0),
            int(away_form["sample"] or 0),
            len(home_venue),
            len(away_venue),
        )
        < MIN_TEAM_HISTORY
        or len(league_matches) < MIN_LEAGUE_HISTORY
    ):
        return missing

    league_home_avg = float(league_matches["home_goals"].mean())
    league_away_avg = float(league_matches["away_goals"].mean())
    if league_home_avg <= 0 or league_away_avg <= 0:
        missing["stats_suggestion"] = "Insufficient league scoring baseline"
        return missing

    features = {
        "home_attack_overall": home_form["scored"],
        "home_defense_overall": home_form["conceded"],
        "away_attack_overall": away_form["scored"],
        "away_defense_overall": away_form["conceded"],
        "home_attack_at_home": float(home_venue["home_goals"].mean()),
        "home_defense_at_home": float(home_venue["away_goals"].mean()),
        "away_attack_away": float(away_venue["away_goals"].mean()),
        "away_defense_away": float(away_venue["home_goals"].mean()),
    }
    lambda_home, lambda_away = estimate_lambdas_from_attack_defense(
        features,
        league_home_avg=league_home_avg,
        league_away_avg=league_away_avg,
        venue_weight=0.65,
        goal_scale=PRODUCTION_GOAL_SCALE,
    )
    projection = project_match_from_lambdas(lambda_home, lambda_away)
    over_probability = float(projection["totals"]["2.5"]["over"])
    if over_probability >= OVER_LEAN_THRESHOLD:
        suggestion = "Over 2.5 lean"
    elif over_probability <= UNDER_LEAN_THRESHOLD:
        suggestion = "Under 2.5 lean"
    else:
        suggestion = "No clear totals lean"

    top_score = projection["top_scores"][0]
    match_result = projection["match_result"]
    market_probabilities = {
        f"model_{side}{line.replace('.', '')}_probability": float(
            projection["totals"][line][direction]
        )
        for line in ("0.5", "1.5", "2.5", "3.5", "4.5")
        for side, direction in (("o", "over"), ("u", "under"))
    }
    market_probabilities.update(
        {
            f"model_{team}_o{line.replace('.', '')}_probability": float(
                projection["team_totals"][team][line]["over"]
            )
            for team in ("home", "away")
            for line in ("0.5", "1.5")
        }
    )
    return {
        "expected_home_goals": lambda_home,
        "expected_away_goals": lambda_away,
        "most_likely_score": (
            f"{int(top_score['home_goals'])}-{int(top_score['away_goals'])}"
        ),
        "model_o25_probability": over_probability,
        "model_btts_probability": float(projection["btts"]["yes"]),
        "model_btts_no_probability": float(projection["btts"]["no"]),
        "model_home_win_probability": float(match_result["home"]),
        "model_draw_probability": float(match_result["draw"]),
        "model_away_win_probability": float(match_result["away"]),
        "model_double_chance_1x_probability": float(
            match_result["home"] + match_result["draw"]
        ),
        "model_double_chance_12_probability": float(
            match_result["home"] + match_result["away"]
        ),
        "model_double_chance_x2_probability": float(
            match_result["draw"] + match_result["away"]
        ),
        **market_probabilities,
        "stats_suggestion": suggestion,
    }


def build_retrospective_match_table(
    fixtures: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int | None]]:
    required_fixture_columns = {
        "date",
        "league",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
    }
    missing = required_fixture_columns - set(fixtures.columns)
    if missing:
        raise ValueError(
            f"Completed fixtures are missing columns: {', '.join(sorted(missing))}"
        )
    if len(fixtures) != len(forecasts):
        raise ValueError("Fixture and forecast row counts must match.")

    fixture_rows = fixtures.reset_index(drop=True).copy()
    forecast_rows = forecasts.reset_index(drop=True).copy()
    fixture_rows["home_goals"] = pd.to_numeric(
        fixture_rows["home_goals"], errors="coerce"
    )
    fixture_rows["away_goals"] = pd.to_numeric(
        fixture_rows["away_goals"], errors="coerce"
    )
    if fixture_rows[["home_goals", "away_goals"]].isna().any().any():
        raise ValueError("Retrospective fixtures must have completed scores.")

    probability_columns = [
        "model_home_win_probability",
        "model_draw_probability",
        "model_away_win_probability",
    ]
    forecast_probabilities = forecast_rows[probability_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    output = []
    actual_results = []
    predicted_results = []
    one_x_two_briers = []
    over25_briers = []
    btts_briers = []
    outcome_by_probability = {
        "model_home_win_probability": "1",
        "model_draw_probability": "X",
        "model_away_win_probability": "2",
    }

    for index, fixture in fixture_rows.iterrows():
        home_goals = int(fixture["home_goals"])
        away_goals = int(fixture["away_goals"])
        total_goals = home_goals + away_goals
        actual_result = "1" if home_goals > away_goals else (
            "2" if home_goals < away_goals else "X"
        )
        probabilities = forecast_probabilities.iloc[index]
        has_1x2_forecast = probabilities.notna().all()
        predicted_result = (
            outcome_by_probability[str(probabilities.idxmax())]
            if has_1x2_forecast
            else None
        )
        actual_index = {"1": 0, "X": 1, "2": 2}[actual_result]
        probability_values = probabilities.to_numpy(dtype=float)
        if has_1x2_forecast:
            target = np.zeros(3)
            target[actual_index] = 1.0
            one_x_two_briers.append(float(np.square(probability_values - target).sum()))
            actual_results.append(actual_result)
            predicted_results.append(predicted_result)

        over25_probability = pd.to_numeric(
            pd.Series([forecast_rows.iloc[index].get("model_o25_probability")]),
            errors="coerce",
        ).iloc[0]
        btts_probability = pd.to_numeric(
            pd.Series([forecast_rows.iloc[index].get("model_btts_probability")]),
            errors="coerce",
        ).iloc[0]
        btts_result = int(home_goals > 0 and away_goals > 0)
        if pd.notna(over25_probability):
            over25_briers.append(
                float(over25_probability - int(total_goals > 2.5)) ** 2
            )
        if pd.notna(btts_probability):
            btts_briers.append(float(btts_probability - btts_result) ** 2)

        output.append(
            {
                "Data": pd.to_datetime(fixture["date"], errors="coerce").strftime("%d/%m/%Y"),
                "Liga": fixture["league"],
                "Jogo": f"{fixture['home_team']} vs {fixture['away_team']}",
                "Resultado": f"{home_goals}-{away_goals}",
                "Previsão 1X2": predicted_result or "—",
                "P(1/X/2)": (
                    " / ".join(f"{value:.0%}" for value in probability_values)
                    if has_1x2_forecast
                    else "—"
                ),
                "Acertou 1X2": (
                    "Sim" if predicted_result == actual_result else "Não"
                ) if has_1x2_forecast else "—",
                "P(+2.5)": f"{over25_probability:.0%}" if pd.notna(over25_probability) else "—",
                "+2.5 real": "Sim" if total_goals > 2.5 else "Não",
                "P(Ambas marcam)": f"{btts_probability:.0%}" if pd.notna(btts_probability) else "—",
                "Ambas marcam real": "Sim" if btts_result else "Não",
            }
        )

    summary = {
        "matches": len(fixture_rows),
        "rated_1x2": len(predicted_results),
        "rated_over25": len(over25_briers),
        "rated_btts": len(btts_briers),
        "1x2_accuracy": (
            float(np.mean(np.array(actual_results) == np.array(predicted_results)))
            if predicted_results
            else None
        ),
        "1x2_brier_score": float(np.mean(one_x_two_briers)) if one_x_two_briers else None,
        "over25_brier_score": float(np.mean(over25_briers)) if over25_briers else None,
        "btts_brier_score": float(np.mean(btts_briers)) if btts_briers else None,
    }
    return pd.DataFrame(output), summary


def build_strategy_fixture_results(
    fixtures: pd.DataFrame,
    *,
    now: object | None = None,
) -> pd.DataFrame:
    if fixtures.empty:
        return pd.DataFrame(
            columns=[
                "Kickoff",
                "League",
                "Game",
                "Score",
                "Status",
                "Over 2.5 result",
                "O2.5 open",
                "O2.5 current",
            ]
        )

    current_time = pd.Timestamp.now() if now is None else pd.Timestamp(now)
    date_values = fixtures.get("date", pd.Series("", index=fixtures.index)).astype(str)
    time_values = (
        fixtures.get("time", pd.Series("00:00", index=fixtures.index))
        .fillna("00:00")
        .astype(str)
    )
    kickoff = pd.to_datetime(date_values + " " + time_values, errors="coerce")
    home_goals = pd.to_numeric(
        fixtures.get("home_goals", pd.Series(np.nan, index=fixtures.index)),
        errors="coerce",
    )
    away_goals = pd.to_numeric(
        fixtures.get("away_goals", pd.Series(np.nan, index=fixtures.index)),
        errors="coerce",
    )
    has_result = home_goals.notna() & away_goals.notna()
    total_goals = home_goals + away_goals

    return pd.DataFrame(
        {
            "Kickoff": kickoff.dt.strftime("%d/%m/%Y %H:%M").fillna("—"),
            "League": fixtures.get("league", pd.Series("", index=fixtures.index)),
            "Game": (
                fixtures.get("home_team", pd.Series("", index=fixtures.index)).astype(str)
                + " vs "
                + fixtures.get("away_team", pd.Series("", index=fixtures.index)).astype(str)
            ),
            "Score": [
                f"{int(home)}-{int(away)}" if complete else "—"
                for home, away, complete in zip(home_goals, away_goals, has_result)
            ],
            "Status": [
                "Completed"
                if complete
                else (
                    "Awaiting result"
                    if pd.notna(fixture_kickoff) and fixture_kickoff <= current_time
                    else "Upcoming"
                )
                for fixture_kickoff, complete in zip(kickoff, has_result)
            ],
            "Over 2.5 result": [
                ("OVER" if goals >= 3 else "UNDER") if complete else "—"
                for goals, complete in zip(total_goals, has_result)
            ],
            "O2.5 open": pd.to_numeric(
                fixtures.get("odd_over25_open", pd.Series(np.nan, index=fixtures.index)),
                errors="coerce",
            ).round(2),
            "O2.5 current": pd.to_numeric(
                fixtures.get("odd_over25_current", pd.Series(np.nan, index=fixtures.index)),
                errors="coerce",
            ).round(2),
        },
        index=fixtures.index,
    )


def build_paper_trade_analysis(
    paper_trades: pd.DataFrame,
) -> dict[str, object]:
    required = {
        "fixture_date",
        "league",
        "signal",
        "status",
        "planned_stake",
        "profit",
    }
    missing = required - set(paper_trades.columns)
    if missing:
        raise ValueError(
            f"Paper trades are missing columns: {', '.join(sorted(missing))}"
        )

    trades = paper_trades.copy()
    trades["status"] = trades["status"].fillna("").astype(str).str.upper()
    trades["signal"] = pd.to_numeric(trades["signal"], errors="coerce")
    trades["planned_stake"] = pd.to_numeric(
        trades["planned_stake"],
        errors="coerce",
    )
    trades["profit"] = pd.to_numeric(trades["profit"], errors="coerce")
    trades["fixture_date"] = pd.to_datetime(
        trades["fixture_date"],
        errors="coerce",
    )
    trades = trades.loc[
        (trades["status"] == "RESOLVED")
        & (trades["signal"] == 1)
        & np.isfinite(trades["planned_stake"])
        & (trades["planned_stake"] > 0)
        & np.isfinite(trades["profit"])
        & trades["fixture_date"].notna()
    ].copy()

    if "fixture_time" in trades.columns:
        trades = trades.sort_values(
            ["fixture_date", "fixture_time"],
            kind="stable",
        )
    else:
        trades = trades.sort_values("fixture_date", kind="stable")
    trades = trades.reset_index(drop=True)
    trades["cumulative_profit_units"] = trades["profit"].cumsum()
    trades["cumulative_roi_pct"] = (
        trades["profit"].cumsum() / trades["planned_stake"].cumsum() * 100
    )
    running_peak = trades["cumulative_profit_units"].cummax().clip(lower=0)
    trades["drawdown_units"] = trades["cumulative_profit_units"] - running_peak

    total_stake = float(trades["planned_stake"].sum())
    total_profit = float(trades["profit"].sum())
    resolved_results = pd.to_numeric(
        trades.get("result_over25", pd.Series(np.nan, index=trades.index)),
        errors="coerce",
    )
    result_values = resolved_results.dropna()
    monthly = trades.assign(
        month=trades["fixture_date"].dt.to_period("M").astype(str)
    ).groupby("month", as_index=False, sort=True).agg(
        bets=("profit", "size"),
        stake_units=("planned_stake", "sum"),
        profit_units=("profit", "sum"),
    )
    monthly["roi_pct"] = (
        monthly["profit_units"] / monthly["stake_units"] * 100
    )

    leagues = trades.groupby("league", as_index=False, dropna=False).agg(
        bets=("profit", "size"),
        stake_units=("planned_stake", "sum"),
        profit_units=("profit", "sum"),
    )
    leagues["roi_pct"] = leagues["profit_units"] / leagues["stake_units"] * 100
    leagues = leagues.sort_values(
        ["profit_units", "bets"],
        ascending=[False, False],
        kind="stable",
    ).reset_index(drop=True)

    summary = {
        "bets": len(trades),
        "stake_units": total_stake,
        "profit_units": total_profit,
        "roi_pct": total_profit / total_stake * 100 if total_stake else None,
        "hit_rate_pct": (
            float(result_values.mean() * 100) if not result_values.empty else None
        ),
        "max_drawdown_units": (
            float(trades["drawdown_units"].min()) if not trades.empty else 0.0
        ),
    }
    return {
        "summary": summary,
        "trades": trades,
        "monthly": monthly,
        "leagues": leagues,
    }


def _valid_odd(value: object) -> float | None:
    try:
        odd = float(value)
    except (TypeError, ValueError):
        return None
    return odd if math.isfinite(odd) and odd > 1.0 else None


def _rate(matches: pd.DataFrame) -> float | None:
    return float(matches["over25"].mean()) if not matches.empty else None


def _average(matches: pd.DataFrame, column: str) -> float | None:
    return float(matches[column].mean()) if not matches.empty else None