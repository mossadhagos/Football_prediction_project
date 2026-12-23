import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.pipeline.etl import DB_PATH, TABLE
from backend.pipeline.features import FORM_GROUPS, add_form

MODEL_PATH = Path(__file__).resolve().parents[4] / "models"
# closing odds: predictions are made just before kick-off. Order: home, draw, away
ODDS = ["avg_close_home", "avg_close_draw", "avg_close_away"]
TARGET = "result"
# inputs of the stats-only model
STATS_FORM = FORM_GROUPS["goals"] + FORM_GROUPS["shots_on_target"] + FORM_GROUPS["expected_shots"]
LABELS = ["A", "D", "H"]  # alphabetical, the order sklearn uses
VALID_SEASONS = [2023, 2024, 2025]
HOLDOUT_SEASON = 2026  # only scored with --final, once the model is chosen


def load_data() -> pd.DataFrame:
    """Read the matches table from DuckDB."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        df = con.execute(f"SELECT * FROM {TABLE}").df()
    print(f"Loaded {len(df)} matches from {DB_PATH}")
    return df


# splitting based on time: train on everything before the season, test on it
def split(df: pd.DataFrame, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df[df["season"] < season], df[df["season"] == season]


# turning odds into probabilities that sum to 1 (removes the bookmaker margin, which
# changes between seasons), plus any form columns as they are
def make_features(
    df: pd.DataFrame, form: list[str] | None = None, use_odds: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    if not use_odds:
        return df[form], df[TARGET]
    df = df.dropna(subset=ODDS)
    X = 1 / df[ODDS]
    X = X.div(X.sum(axis=1), axis=0)
    if form:
        X = X.join(df[form])
    return X, df[TARGET]


def build_model():
    # the imputer fills in form for teams with fewer than 5 earlier matches
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def train(X_train: pd.DataFrame, y_train: pd.Series):
    model = build_model()
    model.fit(X_train, y_train)
    return model


def bookmaker_probs(X: pd.DataFrame) -> np.ndarray:
    """The odds' own probabilities in LABELS order."""
    return X[ODDS[::-1]].to_numpy()  # home, draw, away -> away, draw, home


def score_probs(y: pd.Series, probs: np.ndarray) -> dict:
    picks = np.array(LABELS)[probs.argmax(axis=1)]
    return {"accuracy": accuracy_score(y, picks), "log_loss": log_loss(y, probs, labels=LABELS)}


def walk_forward(df: pd.DataFrame, form: list[str] | None = None, use_odds: bool = True) -> pd.DataFrame:
    """Score each validation season with a model trained only on the seasons before it."""
    rows = {}
    for season in VALID_SEASONS:
        train_df, test_df = split(df, season)
        X_test, y_test = make_features(test_df, form, use_odds)
        model = train(*make_features(train_df, form, use_odds))
        rows[season] = score_probs(y_test, model.predict_proba(X_test))
    return pd.DataFrame(rows).T


def bookmaker_walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for season in VALID_SEASONS:
        X, y = make_features(split(df, season)[1])
        rows[season] = score_probs(y, bookmaker_probs(X))
    return pd.DataFrame(rows).T


def select_form(df: pd.DataFrame) -> list[str]:
    """Add one form group at a time, keep it only if log loss improves in every season."""
    kept: list[str] = []
    best = walk_forward(df)["log_loss"]
    for name, cols in FORM_GROUPS.items():
        loss = walk_forward(df, kept + cols)["log_loss"]
        gain = best - loss
        keep = bool((gain > 0).all())
        print(f"  {name:<16} gain {gain.round(4).tolist()}  {'keep' if keep else 'drop'}")
        if gain.max() > 0.01:
            print("    WARNING: gain above 0.01, check this group for leaks")
        if keep:
            kept, best = kept + cols, loss
    return kept


def save(model, name: str = "logreg_v1.joblib") -> Path:
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    path = MODEL_PATH / name
    joblib.dump(model, path)
    print(f"Saved model to {path}")
    return path


def main(final: bool = False) -> None:
    df = add_form(load_data())

    print(f"\nForm groups against odds only, seasons {VALID_SEASONS}:")
    form = select_form(df)
    print(f"Form columns kept: {form or 'none'}")

    results = pd.concat({
        "odds model": walk_forward(df, form),
        "stats model": walk_forward(df, STATS_FORM, use_odds=False),
        "bookmaker": bookmaker_walk_forward(df),
    }, axis=1)
    results.loc["mean"] = results.mean()
    print("\n" + results.round(4).to_string())

    train_df, holdout_df = split(df, HOLDOUT_SEASON)
    if final:
        X, y = make_features(holdout_df)
        s = score_probs(y, bookmaker_probs(X))
        print(f"\nHeld-out season {HOLDOUT_SEASON}: bookmaker  accuracy {s['accuracy']:.3f}  log loss {s['log_loss']:.4f}")
    for name, cols, use_odds in [("logreg_v1", form, True), ("stats_v1", STATS_FORM, False)]:
        X_train, y_train = make_features(train_df, cols, use_odds)
        model = train(X_train, y_train)
        print(f"\n{name}: trained on {len(X_train)} matches before season {HOLDOUT_SEASON}")
        if final:
            X, y = make_features(holdout_df, cols, use_odds)
            s = score_probs(y, model.predict_proba(X))
            print(f"Held-out season {HOLDOUT_SEASON}: accuracy {s['accuracy']:.3f}  log loss {s['log_loss']:.4f}")
        save(model, f"{name}.joblib")


if __name__ == "__main__":
    main(final="--final" in sys.argv)
