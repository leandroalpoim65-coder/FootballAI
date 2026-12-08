from __future__ import annotations

import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from libsql_client import create_client_sync

from agent.market_value import rank_market_values, select_research_candidates
from agent.strategy_advisor import (
    evaluate_strategies,
    select_live_opportunities,
)
from dashboard_stats import (
    build_over25_support_table,
    build_retrospective_match_table,
    probability_commentary,
    probability_comparison_commentary,
)
from ml.paper_trade import DIVISION_LEAGUE_MAP, LEAGUE_ALIASES, normalize_league

TZ = ZoneInfo("Europe/Lisbon")
MAX_FIXTURES = 50

st.set_page_config(
    page_title="FootballAI | Análise de Jogos",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    .block-container {max-width: 1440px; padding-top: 1.5rem; padding-bottom: 3rem;}
    [data-testid="stAppViewContainer"] {background: linear-gradient(180deg, rgba(16, 185, 129, .035), transparent 22rem);}
    [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
    [data-testid="stSidebar"] [data-testid="stMarkdown"] h1 {font-size: 1.25rem;}
    .hero {
        position: relative; overflow: hidden; margin: .25rem 0 1.8rem; padding: 1.5rem 1.7rem;
        border: 1px solid rgba(16,185,129,.28); border-radius: 20px;
        background: linear-gradient(120deg, rgba(6,78,59,.96), rgba(15,118,110,.92) 58%, rgba(13,148,136,.86));
        color: #f0fdfa; box-shadow: 0 16px 38px rgba(6,78,59,.14);
    }
    .hero:after {
        content: ""; position: absolute; width: 18rem; height: 18rem; right: -5rem; top: -10rem;
        border: 1px solid rgba(255,255,255,.15); border-radius: 50%;
        box-shadow: 0 0 0 2rem rgba(255,255,255,.035), 0 0 0 4rem rgba(255,255,255,.025);
    }
    .hero-kicker {font-size: .72rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; opacity: .78;}
    .hero-title {margin: .25rem 0; font-size: clamp(1.8rem, 4vw, 2.5rem); font-weight: 760; letter-spacing: -.04em;}
    .hero-subtitle {max-width: 44rem; font-size: .98rem; opacity: .88;}
    h2 {letter-spacing: -.025em;}
    h3 {letter-spacing: -.015em;}
    [data-testid="stMetric"] {
        min-height: 7rem; border: 1px solid rgba(128,128,128,.2);
        border-radius: 16px; padding: 1rem 1.1rem;
        background: linear-gradient(145deg, rgba(16,185,129,.09), rgba(128,128,128,.035));
        box-shadow: 0 6px 18px rgba(0,0,0,.035);
    }
    [data-testid="stMetricLabel"] {font-weight: 600;}
    [data-testid="stMetricValue"] {font-size: 1.55rem; font-weight: 720;}
    [data-testid="stTabs"] [role="tablist"] {gap: .45rem; border-bottom: 1px solid rgba(128,128,128,.18);}
    [data-testid="stTabs"] button[role="tab"] {border-radius: 10px 10px 0 0; padding: .65rem 1rem;}
    [data-testid="stDataFrame"], [data-testid="stTable"] {border: 1px solid rgba(128,128,128,.16); border-radius: 12px; overflow: hidden;}
    [data-testid="stAlert"] {border-radius: 14px;}
    [data-testid="stExpander"] {border: 1px solid rgba(128,128,128,.18); border-radius: 12px;}
    [data-testid="stButton"] button {border-radius: 10px; font-weight: 600; transition: transform .15s ease, box-shadow .15s ease;}
    [data-testid="stButton"] button:hover {transform: translateY(-1px); box-shadow: 0 6px 14px rgba(0,0,0,.08);}
    @media (max-width: 700px) {
        .block-container {padding: 1rem .75rem 2rem;}
        .hero {padding: 1.2rem; border-radius: 16px;}
        [data-testid="stMetric"] {min-height: 6rem; padding: .8rem;}
        [data-testid="stMetricValue"] {font-size: 1.2rem;}
        [data-testid="stTabs"] [role="tablist"] {gap: .1rem;}
        [data-testid="stTabs"] button[role="tab"] {padding: .55rem .65rem;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_setting(name: str) -> str:
    value = os.getenv(name, "")
    if not value:
        try:
            value = st.secrets.get(name, "")
        except (FileNotFoundError, KeyError):
            value = ""
    return str(value or "").strip()


def connect():
    url, token = read_setting("TURSO_DATABASE_URL"), read_setting("TURSO_AUTH_TOKEN")
    if not url or not token:
        raise RuntimeError("Configura TURSO_DATABASE_URL e TURSO_AUTH_TOKEN nos secrets do Streamlit.")
    if url.startswith("libsql://"):
        url = "https://" + url.removeprefix("libsql://")
    return create_client_sync(url, auth_token=token)


@st.cache_data(ttl=60, show_spinner=False)
def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    connection = connect()
    try:
        result = connection.execute(sql, params or None)
        return pd.DataFrame([row.astuple() for row in result.rows], columns=result.columns)
    finally:
        connection.close()


@st.cache_data(ttl=60, show_spinner=False)
def tables() -> set[str]:
    result = query("SELECT name FROM sqlite_master WHERE type='table'")
    return set(result["name"].astype(str))


def league_names(values: pd.Series) -> tuple[str, ...]:
    raw = {str(value).strip() for value in values.dropna() if str(value).strip()}
    canonical = {
        DIVISION_LEAGUE_MAP.get(value.upper(), normalize_league(value) or value)
        for value in raw
    }
    aliases = {alias for alias, target in LEAGUE_ALIASES.items() if target in canonical}
    divisions = {division for division, target in DIVISION_LEAGUE_MAP.items() if target in canonical}
    return tuple(sorted(raw | canonical | aliases | divisions))


@st.cache_data(ttl=1800, show_spinner=False)
def load_goal_history(leagues: tuple[str, ...], start_date: str, end_date: str) -> pd.DataFrame:
    if not leagues:
        return pd.DataFrame(
            columns=["date", "league", "home_team", "away_team", "home_goals", "away_goals"]
        )
    placeholders = ",".join("?" for _ in leagues)
    sql = f"""
        SELECT date, league, home_team, away_team, home_goals, away_goals
        FROM matches
        WHERE league COLLATE NOCASE IN ({placeholders})
          AND date >= ? AND date < ?
          AND home_goals IS NOT NULL AND away_goals IS NOT NULL
        ORDER BY date
    """
    params = (*leagues, start_date, end_date)
    history = query(sql, params)
    if "uefa_matches" not in tables():
        return history

    uefa_history = query(
        f"""
        SELECT date, league, home_team, away_team, home_goals, away_goals
        FROM uefa_matches
        WHERE league COLLATE NOCASE IN ({placeholders})
          AND date >= ? AND date < ?
          AND home_goals IS NOT NULL AND away_goals IS NOT NULL
        ORDER BY date
        """,
        params,
    )
    combined = pd.concat([history, uefa_history], ignore_index=True)
    return combined.drop_duplicates(
        subset=["date", "league", "home_team", "away_team"],
        keep="last",
    ).sort_values("date", kind="stable").reset_index(drop=True)


def load_fixture_support(fixtures: pd.DataFrame) -> pd.DataFrame:
    if fixtures.empty:
        return pd.DataFrame()
    dates = pd.to_datetime(fixtures["date"], errors="coerce").dropna()
    if dates.empty:
        return pd.DataFrame()
    start = (dates.min().normalize() - pd.DateOffset(years=3)).strftime("%Y-%m-%d")
    end = (dates.max().normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    history = load_goal_history(league_names(fixtures["league"]), start, end)
    return build_over25_support_table(fixtures, history)


def pct(value: object) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):.1%}"


def load_upcoming() -> pd.DataFrame:
    data = query("SELECT * FROM upcoming_matches WHERE active=1 ORDER BY date,time,league,home_team")
    if data.empty:
        return data
    data = data.copy()
    date = data["date"].fillna("").astype(str)
    time = data["time"].fillna("").astype(str).str.strip()
    has_time = time.str.strip().str.fullmatch(r"\d{1,2}:\d{2}(?::\d{2})?")
    data["fixture_datetime"] = pd.to_datetime(
        (date + " " + time.str.slice(0, 5)).where(has_time), errors="coerce"
    )
    now = pd.Timestamp.now(tz=TZ).tz_localize(None)
    data["minutes_to_kickoff"] = (data["fixture_datetime"] - now).dt.total_seconds() / 60
    return data


def filter_future(fixtures: pd.DataFrame) -> pd.DataFrame:
    if fixtures.empty:
        return fixtures
    future = fixtures.loc[fixtures["minutes_to_kickoff"] > 0].copy()
    missing_time = int(fixtures["fixture_datetime"].isna().sum())
    if missing_time:
        st.caption(f"{missing_time} jogo(s) sem data ou hora válida não aparecem na análise pré-jogo.")
    if future.empty:
        return future
    leagues = sorted(future["league"].dropna().astype(str).unique())
    c1, c2 = st.columns(2)
    selected = c1.multiselect("Ligas", leagues, placeholder="Todas as ligas")
    horizon = c2.selectbox("Período", ["Todos", "24 horas", "3 dias", "7 dias"])
    if selected:
        future = future.loc[future["league"].isin(selected)]
    limits = {"24 horas": 1440, "3 dias": 4320, "7 dias": 10080}
    if horizon in limits:
        future = future.loc[future["minutes_to_kickoff"] <= limits[horizon]]
    return future.sort_values("fixture_datetime").reset_index(drop=True)


def probability_table(rows: list[tuple[str, object]]) -> None:
    display = pd.DataFrame(
        [
            {"Mercado": label, "Probabilidade (%)": None if pd.isna(value) else float(value) * 100}
            for label, value in rows
        ]
    )
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Probabilidade (%)": st.column_config.ProgressColumn(
                "Probabilidade", min_value=0, max_value=100, format="%.1f%%"
            )
        },
    )


def render_match_analysis(fixtures: pd.DataFrame) -> None:
    st.header("📊 Análise de jogos")
    st.caption("Escolhe um encontro para explorar probabilidades e forma recente.")
    future = filter_future(fixtures)
    if future.empty:
        st.info("Não há jogos futuros para os filtros selecionados.")
        return
    if len(future) > MAX_FIXTURES:
        st.caption(f"A mostrar os próximos {MAX_FIXTURES} de {len(future)} jogos. Filtra por liga ou período.")
    future = future.head(MAX_FIXTURES)
    stats = load_fixture_support(future)
    if stats.empty:
        st.info("Não foi possível gerar a análise: verifica as datas dos jogos.")
        return

    labels = [
        f"{row['date']} · {row['time']} · {row['home_team']} vs {row['away_team']} · {row['league']}"
        for _, row in stats.iterrows()
    ]
    selected = st.selectbox("Jogo", range(len(labels)), format_func=lambda index: labels[index])
    game = stats.iloc[selected]
    st.subheader(f"{game['home_team']} vs {game['away_team']}")
    st.caption(f"{game['league']} · {game['date']} às {game['time']} · hora de Lisboa")
    if pd.isna(game["expected_home_goals"]):
        st.warning(
            "Histórico insuficiente para estimar probabilidades. São necessários pelo menos "
            "3 jogos recentes de cada equipa e 10 jogos da liga. Se houver menos jogos no "
            "estádio relevante, o modelo usa a forma geral da equipa."
        )
        return

    metrics = st.columns(3)
    metrics[0].metric("Golos previstos · casa", f"{game['expected_home_goals']:.2f}")
    metrics[1].metric("Golos previstos · fora", f"{game['expected_away_goals']:.2f}")
    metrics[2].metric("Resultado exato mais provável", game["most_likely_score"])
    st.caption("Golos previstos são médias do modelo, não xG medido a partir de remates.")
    result, totals, teams = st.tabs(["Resultado", "Golos", "Equipas"])
    with result:
        result_probabilities = [
            ("Vitória da casa (1)", game["model_home_win_probability"]),
            ("Empate (X)", game["model_draw_probability"]),
            ("Vitória de fora (2)", game["model_away_win_probability"]),
        ]
        probability_table([
            *result_probabilities,
            ("Dupla hipótese 1X", game["model_double_chance_1x_probability"]),
            ("Dupla hipótese 12", game["model_double_chance_12_probability"]),
            ("Dupla hipótese X2", game["model_double_chance_x2_probability"]),
        ])
        most_likely_result = max(
            result_probabilities,
            key=lambda item: float(item[1]),
        )
        other_results_probability = 1.0 - float(most_likely_result[1])
        st.caption(
            f"Leitura: {most_likely_result[0]} é o resultado isolado mais provável "
            f"({pct(most_likely_result[1])}); os outros resultados somam "
            f"{pct(other_results_probability)}."
        )
    with totals:
        probability_table([
            (f"{side} de {line} golos", game[f"model_{prefix}{code}_probability"])
            for line, code in (("1.5", "15"), ("2.5", "25"), ("3.5", "35"), ("4.5", "45"))
            for side, prefix in (("Mais", "o"), ("Menos", "u"))
        ])
        st.caption(
            " · ".join(
                probability_commentary(
                    f"Mais de {line}",
                    game[f"model_o{code}_probability"],
                )
                for line, code in (("1.5", "15"), ("2.5", "25"), ("3.5", "35"), ("4.5", "45"))
            )
        )
    with teams:
        probability_table([
            ("Ambas marcam · sim", game["model_btts_probability"]),
            ("Ambas marcam · não", game["model_btts_no_probability"]),
            ("Casa marca pelo menos 1", game["model_home_o05_probability"]),
            ("Casa marca pelo menos 2", game["model_home_o15_probability"]),
            ("Fora marca pelo menos 1", game["model_away_o05_probability"]),
            ("Fora marca pelo menos 2", game["model_away_o15_probability"]),
        ])
        st.caption(
            " · ".join(
                probability_commentary(label, game[column])
                for label, column in (
                    ("Ambas marcam · sim", "model_btts_probability"),
                    ("Casa marca pelo menos 1", "model_home_o05_probability"),
                    ("Casa marca pelo menos 2", "model_home_o15_probability"),
                    ("Fora marca pelo menos 1", "model_away_o05_probability"),
                    ("Fora marca pelo menos 2", "model_away_o15_probability"),
                )
            )
        )
    with st.expander("Histórico utilizado"):
        st.write(
            f"Últimos jogos gerais: casa {game['home_form_sample']}, fora {game['away_form_sample']}; "
            f"em casa/fora: {game['home_sample']}/{game['away_sample']}; "
            f"jogos da liga: {game['league_sample']}."
        )
        st.write(
            f"Último jogo da liga usado: {game['league_history_latest_date'] or '—'} "
            f"(idade à data do encontro: {game['league_history_age_days']} dias)."
        )
    st.caption(
        "As probabilidades são estimativas experimentais do modelo Poisson, não calibradas "
        "nem garantidas. Uma probabilidade de 70% não significa certeza neste jogo; o modelo "
        "usa resultados anteriores e não inclui lesões ou notícias."
    )


def render_market_value_agent(fixtures: pd.DataFrame, available_tables: set[str]) -> None:
    st.header("🤖 Agente de odds")
    st.caption("Compara as probabilidades do modelo com as odds disponíveis.")
    st.warning(
        "Investigação apenas: o modelo sobrestimou probabilidades em testes históricos. "
        "VE positivo não garante lucro nem é uma recomendação. O agente não coloca apostas."
    )
    view = st.radio(
        "Vista",
        ["Todos os mercados", "Estratégia experimental", "Agente de estratégias"],
        horizontal=True,
    )
    strategy_reports = []
    if view == "Agente de estratégias":
        strategy_reports = load_strategy_reports(available_tables)
        render_strategy_report(strategy_reports)
    if "multi_market_odds" not in available_tables:
        st.info("Ainda não há odds multi-mercado na base de dados.")
        return
    future = filter_future(fixtures)
    if future.empty:
        st.info("Não há jogos futuros para os filtros selecionados.")
        return
    if len(future) > MAX_FIXTURES:
        st.caption(f"A analisar os próximos {MAX_FIXTURES} de {len(future)} jogos.")
    future = future.head(MAX_FIXTURES)
    if "fixture_key" not in future.columns:
        st.error("O feed de jogos não contém o identificador necessário para ligar as odds.")
        return
    forecasts = load_fixture_support(future)
    if forecasts.empty:
        st.info("Não foi possível analisar as datas destes jogos.")
        return
    odds = query(
        """
        SELECT fixture_key, market, selection, line, current_odd,
               current_observed_at, current_source, current_bookmakers_count
        FROM multi_market_odds
        WHERE fixture_date >= ? AND fixture_date <= ?
        """,
        (str(future["date"].min()), str(future["date"].max())),
    )
    if odds.empty:
        st.info("Não há odds registadas para os jogos selecionados.")
        return
    opportunities, summary = rank_market_values(
        future.to_dict("records"),
        forecasts.to_dict("records"),
        odds.loc[odds["fixture_key"].isin(future["fixture_key"])].to_dict("records"),
        now=datetime.now(timezone.utc),
    )
    st.caption(
        f"{summary['no_history']} jogo(s) sem histórico ou identificador válido; "
        f"{summary['excluded_odds']} odd(s) excluídas. São usadas apenas odds observadas "
        "nas últimas 24 horas e antes do jogo."
    )
    if not opportunities:
        st.info("Não há mercados com histórico e odds recentes suficientes.")
        return
    if view == "Estratégia experimental":
        st.info(
            "Maior VE positivo por jogo, odd até 5, apenas 1X2 e +/-2.5. "
            "A estratégia perdeu nas épocas históricas analisadas e exige as cinco odds."
        )
        candidates = select_research_candidates(opportunities)
    elif view == "Agente de estratégias":
        eligible = next(
            (report for report in strategy_reports if report["eligible"]),
            None,
        )
        if eligible is None:
            st.info("Sem estratégia aprovada no teste temporal; o agente não seleciona jogos.")
            return
        strategy = eligible["strategy"]
        st.info(f"A aplicar em modo de observação a estratégia **{strategy.name}**.")
        candidates = [
            item["selection"]
            for item in select_live_opportunities(opportunities, strategy)
        ]
    else:
        positive_only = st.checkbox("Mostrar apenas VE estimado positivo", value=False)
        sort_by = st.selectbox("Ordenar por", ["Probabilidade", "Valor esperado"])
        candidates = [row for row in opportunities if not positive_only or row["ev"] > 0]
        if sort_by == "Probabilidade":
            candidates.sort(key=lambda row: (-row["probability"], -row["ev"]))
    if not candidates:
        st.info("Nenhum mercado cumpre os critérios desta vista.")
        return
    markets = {
        "h2h": "Resultado 1X2", "btts": "Ambas marcam", "totals": "Total de golos",
        "team_total_home": "Golos da casa", "team_total_away": "Golos de fora",
    }
    selections = {
        "home": "Casa", "draw": "Empate", "away": "Fora",
        "yes": "Sim", "no": "Não", "over": "Mais de", "under": "Menos de",
    }
    display = pd.DataFrame([
        {
            "Data": row["date"], "Hora Lisboa": row["time"], "Liga": row["league"],
            "Jogo": f"{row['home_team']} vs {row['away_team']}",
            "Mercado": markets[row["market"]],
            "Seleção": selections[row["selection"]] + (
                f" {row['line']:.1f}"
                if row["market"] in {"totals", "team_total_home", "team_total_away"} else ""
            ),
            "Prob. modelo": pct(row["probability"]), "Odd": f"{row['odd']:.2f}",
            "Prob. implícita": pct(row["implied_probability"]), "VE estimado": f"{row['ev']:+.1%}",
            "Leitura": probability_comparison_commentary(
                row["probability"], row["implied_probability"]
            ),
            "Observada (Lisboa)": row["observed_at"].astimezone(TZ).strftime("%d/%m/%Y %H:%M"),
            "Fonte": row["source"], "Casas": row["bookmakers_count"],
        }
        for row in candidates
    ])
    st.dataframe(display, width="stretch", hide_index=True)
    st.caption(
        "VE = probabilidade × odd − 1. A probabilidade implícita é 1/odd e inclui a margem da casa. "
        "As odds podem ser medianas de várias casas, não uma cotação individual. "
        "Linhas asiáticas inteiras ou fracionadas não são incluídas."
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_strategy_history() -> pd.DataFrame:
    columns = query("PRAGMA table_info(goal_model_shadow)")
    if columns.empty or not {
        "status", "fixture_date", "fixture_key", "market_values_json",
        "home_goals", "away_goals",
    }.issubset(set(columns["name"].astype(str))):
        return pd.DataFrame()
    return query(
        """
        SELECT id, fixture_key, fixture_date, market_values_json, home_goals, away_goals
        FROM (
            SELECT id, fixture_key, fixture_date, market_values_json, home_goals, away_goals
            FROM goal_model_shadow
            WHERE status = 'SETTLED'
              AND market_values_json IS NOT NULL
              AND home_goals IS NOT NULL AND away_goals IS NOT NULL
            ORDER BY fixture_date DESC
            LIMIT 3000
        )
        ORDER BY fixture_date, id
        """
    )


def load_strategy_reports(available_tables: set[str]) -> list[dict]:
    if "goal_model_shadow" not in available_tables:
        return []
    history = load_strategy_history()
    return evaluate_strategies(history.to_dict("records"))


def render_strategy_report(reports: list[dict]) -> None:
    st.subheader("Agente especialista em estratégias")
    st.caption(
        "Compara três regras fixas em dados liquidados: 70% inicial para desenvolvimento e "
        "30% final como holdout cronológico. No máximo uma seleção por jogo; sem stake real."
    )
    if not reports:
        st.warning(
            "Não há histórico de odds e resultados liquidados suficiente na tabela "
            "`goal_model_shadow` para avaliar estratégias."
        )
        return
    display = []
    for report in reports:
        strategy = report["strategy"]
        development, holdout = report["development"], report["holdout"]
        display.append(
            {
                "Estratégia": strategy.name,
                "Regra": (
                    f"Prob. ≥ {strategy.min_probability:.0%}; "
                    f"VE ≥ {strategy.min_ev:.0%}; "
                    f"odds {strategy.min_odd:.2f}–{strategy.max_odd:.2f}"
                ),
                "Seleções treino": development["picks"],
                "ROI treino": pct(development["roi"]),
                "Seleções holdout": holdout["picks"],
                "ROI holdout": pct(holdout["roi"]),
                "Estado": "Elegível para observação" if report["eligible"] else "Não aprovada",
            }
        )
    st.dataframe(pd.DataFrame(display), width="stretch", hide_index=True)
    eligible = next((report for report in reports if report["eligible"]), None)
    if eligible:
        st.success(
            f"{eligible['strategy'].name} passou o critério interno e pode filtrar mercados "
            "atuais em modo de observação."
        )
    else:
        st.warning(
            "Nenhuma regra passou o critério: mínimo de 50 seleções no desenvolvimento, "
            "30 no holdout e ROI positivo em ambos. O agente não produz seleções."
        )
    st.caption(
        "Isto é uma triagem experimental, não prova de lucro nem teste independente: "
        "os dados podem ter sido usados em pesquisas anteriores e odds/modelo têm limitações."
    )


def render_results() -> None:
    st.header("🧪 Resultados e validação")
    st.caption("Compara o modelo com jogos concluídos, usando apenas histórico anterior a cada encontro.")
    c1, c2 = st.columns(2)
    period = c1.selectbox("Período", ["30 dias", "90 dias", "1 ano"])
    limit = c2.selectbox("Número máximo de jogos", [10, 25, 50, 100], index=1)
    days = {"30 dias": 30, "90 dias": 90, "1 ano": 365}[period]
    today = pd.Timestamp.now(tz=TZ).date()
    cutoff = (today - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    tomorrow = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    fixtures = query(
        """
        SELECT date, league, home_team, away_team, home_goals, away_goals
        FROM matches
        WHERE date >= ? AND date < ?
          AND home_goals IS NOT NULL AND away_goals IS NOT NULL
        ORDER BY date DESC, league, home_team
        LIMIT ?
        """,
        (cutoff, tomorrow, limit),
    )
    if fixtures.empty:
        st.info("Não há resultados concluídos no período escolhido.")
        return
    forecasts = load_fixture_support(fixtures)
    if forecasts.empty:
        st.info("Não foi possível gerar previsões para os jogos selecionados.")
        return
    table, summary = build_retrospective_match_table(fixtures, forecasts)
    metrics = st.columns(4)
    metrics[0].metric("Jogos concluídos", summary["matches"])
    metrics[1].metric("1X2 avaliados", summary["rated_1x2"])
    metrics[2].metric("Acerto 1X2", pct(summary["1x2_accuracy"]))
    metrics[3].metric(
        "Brier 1X2",
        f"{summary['1x2_brier_score']:.3f}" if summary["1x2_brier_score"] is not None else "—",
    )
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption(
        f"Brier +2.5: {summary['over25_brier_score']:.3f} ({summary['rated_over25']} jogos)"
        if summary["over25_brier_score"] is not None else "Brier +2.5: sem dados."
    )
    st.caption(
        f"Brier ambas marcam: {summary['btts_brier_score']:.3f} ({summary['rated_btts']} jogos)"
        if summary["btts_brier_score"] is not None else "Brier ambas marcam: sem dados."
    )
    st.caption(
        "O Brier mede o erro das probabilidades (0 é perfeito). 1X2 tem três resultados "
        "possíveis e usa uma escala diferente dos mercados binários. A amostra pode ser pequena; "
        "resultados do mesmo dia são excluídos da previsão."
    )


def main() -> None:
    st.sidebar.title("⚽ FootballAI")
    page = st.sidebar.radio("Explorar", ["Análise de jogos", "Agente de odds", "Resultados e validação"])
    if st.sidebar.button("Atualizar dados", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.sidebar.caption("Dados e probabilidades para investigação, não recomendações.")
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">Análise de futebol · Horários de Lisboa</div>
            <div class="hero-title">FootballAI</div>
            <div class="hero-subtitle">
                Probabilidades, mercados e validação histórica — informação experimental
                para explorar jogos, não recomendações de apostas.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        available = tables()
        if "matches" not in available:
            st.error("A tabela de histórico `matches` não está disponível na base de dados.")
            return
        if page == "Resultados e validação":
            render_results()
        elif page == "Agente de odds":
            fixtures = load_upcoming() if "upcoming_matches" in available else pd.DataFrame()
            render_market_value_agent(fixtures, available)
        elif "upcoming_matches" not in available:
            st.info("A tabela de próximos jogos `upcoming_matches` ainda não está disponível.")
        else:
            fixtures = load_upcoming()
            render_match_analysis(fixtures)
    except Exception as exc:
        st.error(
            f"Não foi possível carregar os dados ({type(exc).__name__}). "
            "Confirma os secrets da Turso e a estrutura das tabelas."
        )


main()
