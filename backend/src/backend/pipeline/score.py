from functools import lru_cache

import joblib
import pandas as pd

from backend.pipeline.etl import DB_PATH
from backend.pipeline.features import upcoming_form
from backend.pipeline.train import (
    MODEL_PATH,
    ODDS,
    load_data,
    make_features,
)

MODEL_FILE = MODEL_PATH / "logreg_v1.joblib"
STATS_MODEL_FILE = MODEL_PATH / "stats_v1.joblib"


# Files are kept in memory. The modified time is part of the cache key, so a new
# ETL run or a retrained model is picked up without a restart.
@lru_cache(maxsize=4)
def _read_model(path, modified):
    return joblib.load(path)


@lru_cache(maxsize=1)
def _read_matches(modified) -> pd.DataFrame:
    return load_data()


def load_model(path=MODEL_FILE):
    """Load the trained pipeline (scaler + logistic regression)."""
    return _read_model(path, path.stat().st_mtime)


def load_matches() -> pd.DataFrame:
    """All played matches from the database."""
    return _read_matches(DB_PATH.stat().st_mtime)


def score(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Add prob_home / prob_draw / prob_away and a predicted result to each match."""
    model = model or load_model()
    X, _ = make_features(df)
    probs = pd.DataFrame(model.predict_proba(X), index=X.index, columns=model.classes_)

    out = df.loc[X.index].copy()
    out["prob_home"] = probs["H"]
    out["prob_draw"] = probs["D"]
    out["prob_away"] = probs["A"]
    out["prediction"] = probs.idxmax(axis=1)  # the most likely outcome
    return out


def score_match(home_odds: float, draw_odds: float, away_odds: float) -> dict:
    """Score a single match from its odds, e.g. for the API."""
    if not all(1 < odds < float("inf") for odds in (home_odds, draw_odds, away_odds)):
        raise ValueError("Decimal odds must be higher than 1")
    df = pd.DataFrame([dict(zip(ODDS, [home_odds, draw_odds, away_odds]), result=None)])
    model = load_model()
    if list(model.feature_names_in_) != ODDS:
        raise RuntimeError(
            "logreg_v1 was trained with form columns; score_match only sends odds"
        )
    row = score(df, model).iloc[0]
    return {
        k: round(float(row[k]), 3) for k in ["prob_home", "prob_draw", "prob_away"]
    } | {"prediction": row["prediction"]}


def current_teams() -> dict[str, str]:
    """Teams in the latest season and the league they play in."""
    df = load_matches()
    latest = df[df["season"] == df["season"].max()]
    home = latest[["home_team", "league"]].rename(columns={"home_team": "team"})
    away = latest[["away_team", "league"]].rename(columns={"away_team": "team"})
    teams = (
        pd.concat([home, away]).drop_duplicates("team").sort_values(["league", "team"])
    )
    return dict(zip(teams["team"], teams["league"]))


def score_teams(home_team: str, away_team: str) -> dict:
    """Score an upcoming match from both teams' earlier matches, no odds needed."""
    teams = current_teams()
    unknown = [team for team in (home_team, away_team) if team not in teams]
    if unknown:
        raise ValueError(f"Not playing in the current season: {', '.join(unknown)}")
    if home_team == away_team:
        raise ValueError("Pick two different teams")
    if teams[home_team] != teams[away_team]:
        # ratings are built from league matches, so they can't be compared across leagues
        raise ValueError("Both teams must play in the same league")

    df = load_matches()
    form = upcoming_form(df, home_team, away_team)
    model = load_model(STATS_MODEL_FILE)
    probs = dict(
        zip(model.classes_, model.predict_proba(form[model.feature_names_in_])[0])
    )
    return {
        "prob_home": round(float(probs["H"]), 3),
        "prob_draw": round(float(probs["D"]), 3),
        "prob_away": round(float(probs["A"]), 3),
        "prediction": max(probs, key=probs.get),
        "home_exp_shots": round(float(form["home_exp_shots"].iloc[0]), 1),
        "away_exp_shots": round(float(form["away_exp_shots"].iloc[0]), 1),
        "data_until": df["kickoff"].max().date().isoformat(),
    }


if __name__ == "__main__":
    print(score_match(1.80, 3.60, 4.50))
    print(score_teams("Arsenal", "Chelsea"))
