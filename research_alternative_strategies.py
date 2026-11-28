import argparse
import csv
import itertools
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from ml.goal_model import GoalModelConfig, estimate_lambdas_from_features, project_match_from_lambdas

parser = argparse.ArgumentParser(description="Explore Poisson odds strategies using local football-data CSVs.")
parser.add_argument("data_dir", type=Path, help="Directory containing E0/E1/E2_2223 through _2627 CSVs.")
DATA = parser.parse_args().data_dir
PRICE_COLUMNS = ("B365H", "B365D", "B365A", "B365>2.5", "B365<2.5")
games = []
for div, season in itertools.product(("E0", "E1", "E2"), ("2223", "2324", "2425", "2526", "2627")):
    with (DATA / f"{div}_{season}.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            try:
                date = datetime.strptime(row["Date"], "%d/%m/%Y").date()
                home_goals, away_goals = int(row["FTHG"]), int(row["FTAG"])
            except (TypeError, ValueError):
                continue
            try:
                odds = [float(row[col]) for col in PRICE_COLUMNS]
            except (ValueError, KeyError, TypeError):
                odds = None
            games.append({"div": div, "season": season, "date": date, "home": row["HomeTeam"].strip(),
                          "away": row["AwayTeam"].strip(), "hg": home_goals, "ag": away_goals, "odds": odds})
games.sort(key=lambda g: g["date"])
league_history = defaultdict(list)
home_history = defaultdict(list)
away_history = defaultdict(list)
team_history = defaultdict(list)
records = []
for date, batch in itertools.groupby(games, key=lambda g: g["date"]):
    day = list(batch)
    for game in day:
        if game["season"] == "2223":
            continue
        div, home, away = game["div"], game["home"], game["away"]
        league = league_history[div][-50:]
        hvenue = home_history[(div, home)][-5:]
        avenue = away_history[(div, away)][-5:]
        hform = team_history[(div, home)][-5:]
        aform = team_history[(div, away)][-5:]
        if len(league) < 10 or min(len(hvenue),len(avenue),len(hform),len(aform)) < 3:
            continue
        o = game["odds"]
        if not o or any(not math.isfinite(x) or x <= 1 for x in o):
            continue
        features = {
            "home_avg_scored_5": mean(x[0] for x in hform),
            "home_avg_conceded_5": mean(x[1] for x in hform),
            "away_avg_scored_5": mean(x[0] for x in aform),
            "away_avg_conceded_5": mean(x[1] for x in aform),
            "home_home_avg_scored_5": mean(x[0] for x in hvenue),
            "home_home_avg_conceded_5": mean(x[1] for x in hvenue),
            "away_away_avg_scored_5": mean(x[0] for x in avenue),
            "away_away_avg_conceded_5": mean(x[1] for x in avenue),
        }
        forecasts = []
        for shrink in (0.1, 0.5):
            lh, la = estimate_lambdas_from_features(features, league_home_avg=mean(x[0] for x in league),
                league_away_avg=mean(x[1] for x in league), config=GoalModelConfig(league_shrinkage=shrink))
            proj = project_match_from_lambdas(lh, la)
            forecasts.append([proj["match_result"][x] for x in ("home", "draw", "away")] +
                             [proj["totals"]["2.5"][x] for x in ("over", "under")])
        m = [1/x for x in o]
        m = [x/sum(m[:3]) for x in m[:3]] + [x/sum(m[3:]) for x in m[3:]]
        h, a = game["hg"], game["ag"]
        outcome = [h>a, h==a, h<a, h+a>2, h+a<3]
        records.append((game, forecasts, m, o, outcome))
    for g in day:
        d, h, a, hg, ag = g["div"], g["home"], g["away"], g["hg"], g["ag"]
        league_history[d].append((hg, ag))
        home_history[(d,h)].append((hg,ag))
        away_history[(d,a)].append((ag,hg))
        team_history[(d,h)].append((hg,ag))
        team_history[(d,a)].append((ag,hg))
print("evaluated", {s:sum(r[0]["season"]==s for r in records) for s in ("2324","2425","2526","2627")})
scopes = {
    "all": (0,1,2,3,4), "1x2": (0,1,2), "totals": (3,4),
    "home": (0,), "draw": (1,), "away": (2,), "over": (3,), "under": (4,),
}
params = list(itertools.product((0.1,0.5), (0.5,1.0), (3.0,5.0,100.0), (0.0,0.1), scopes))
results = []
for shrink, weight, max_odd, threshold, scope in params:
    byseason = defaultdict(list)
    byleague = defaultdict(list)
    for game, forecasts, market, odds, outcome in records:
        p = forecasts[0 if shrink==0.1 else 1]
        ev = [(weight*p[i] + (1-weight)*market[i])*odds[i]-1 for i in range(5)]
        eligible = [i for i in scopes[scope] if odds[i] <= max_odd and ev[i] > threshold]
        if not eligible:
            continue
        i = max(eligible, key=lambda i: ev[i])
        profit = odds[i]-1 if outcome[i] else -1
        byseason[game["season"]].append(profit)
        if game["season"] == "2627":
            byleague[game["div"]].append(profit)
    if not all(len(byseason[s]) >= 80 for s in ("2324","2425","2526")):
        continue
    score = min(mean(byseason[s]) for s in ("2324","2425","2526"))
    results.append((score, (shrink,weight,max_odd,threshold,scope), byseason, byleague))
results.sort(key=lambda item:item[0], reverse=True)
print("variants",len(params),"eligible",len(results),"profitable_all_development",sum(x[0]>0 for x in results))
for score, config, seasons, leagues in results[:5]:
    print("config",config,"worstdev",round(score,4), "periods", {s:(len(seasons[s]),round(sum(seasons[s]),2),round(mean(seasons[s]),4) if seasons[s] else None) for s in ("2324","2425","2526","2627")}, "holdout leagues", {k:(len(v),round(sum(v),2)) for k,v in leagues.items()})
