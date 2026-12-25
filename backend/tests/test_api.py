"""The tests use small made-up data and models, so they don't need the database."""

import numpy as np
import pandas as pd
import pytest
from backend.api import app
from backend.pipeline import score
from backend.pipeline.features import add_form
from backend.pipeline.train import ODDS, STATS_FORM, make_features, train
from fastapi.testclient import TestClient

client = TestClient(app)
LEAGUES = {
    "Premier League": ["Arsenal", "Chelsea", "Everton"],
    "La Liga": ["Barcelona", "Sevilla"],
}


def fake_matches() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    pairs = [
        (lg, h, a)
        for lg, teams in LEAGUES.items()
        for h in teams
        for a in teams
        if h != a
    ]
    # Norwich only played in the earlier season
    rows = [(2024, "Premier League", "Norwich", "Arsenal")] + [
        (2025, *pair) for pair in pairs * 12
    ]
    df = pd.DataFrame(rows, columns=["season", "league", "home_team", "away_team"])
    n = len(df)
    df["match_id"] = [f"m{i}" for i in range(n)]
    df["kickoff"] = pd.date_range("2025-01-01", periods=n, freq="D")
    for side, mean in [("home", 1.6), ("away", 1.2)]:
        df[f"{side}_goals"] = rng.poisson(mean, n)
        df[f"{side}_shots"] = rng.poisson(mean * 8, n)
        df[f"{side}_shots_on_target"] = rng.poisson(mean * 3, n)
    df["result"] = np.select(
        [df.home_goals > df.away_goals, df.home_goals < df.away_goals], ["H", "A"], "D"
    )
    # low odds for the side that won, so the model learns that low odds mean likely
    for col, result in zip(ODDS, ["H", "D", "A"]):
        df[col] = np.where(df["result"] == result, 2.0, 4.0) + rng.random(n)
    return df


@pytest.fixture(autouse=True)
def fake_data(monkeypatch):
    df = fake_matches()
    models = {
        score.MODEL_FILE: train(*make_features(df)),
        score.STATS_MODEL_FILE: train(
            *make_features(add_form(df), STATS_FORM, use_odds=False)
        ),
    }
    monkeypatch.setattr(score, "load_matches", lambda: df)
    monkeypatch.setattr(score, "load_model", lambda path=score.MODEL_FILE: models[path])


def check_probabilities(body: dict) -> None:
    probs = {"H": body["prob_home"], "D": body["prob_draw"], "A": body["prob_away"]}
    assert sum(probs.values()) == pytest.approx(1, abs=0.002)
    assert body["prediction"] == max(probs, key=probs.get)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_teams_only_lists_the_current_season():
    teams = {t["team"]: t["league"] for t in client.get("/teams").json()}
    assert teams == {
        team: league for league, names in LEAGUES.items() for team in names
    }


@pytest.mark.parametrize(
    "odds, expected", [((1.3, 5.5, 10), "H"), ((10, 5.5, 1.3), "A")]
)
def test_predict_odds_picks_the_favourite(odds, expected):
    response = client.post(
        "/predict/odds", json=dict(zip(["home_odds", "draw_odds", "away_odds"], odds))
    )
    assert response.status_code == 200
    check_probabilities(response.json())
    assert response.json()["prediction"] == expected


@pytest.mark.parametrize("bad", [1, 0, -2, "abc", None])
def test_predict_odds_rejects_bad_odds(bad):
    response = client.post(
        "/predict/odds", json={"home_odds": bad, "draw_odds": 3.6, "away_odds": 4.5}
    )
    assert response.status_code == 422


def test_score_match_rejects_bad_odds():
    with pytest.raises(ValueError, match="higher than 1"):
        score.score_match(1.0, 3.6, 4.5)


def test_predict_teams():
    response = client.post(
        "/predict/teams", json={"home_team": "Arsenal", "away_team": "Chelsea"}
    )
    assert response.status_code == 200
    body = response.json()
    check_probabilities(body)
    assert body["home_exp_shots"] > 0
    assert body["data_until"] == fake_matches()["kickoff"].max().date().isoformat()


@pytest.mark.parametrize(
    "home, away, message",
    [
        ("Arsenal", "Norwich", "Norwich"),
        ("Arsenal", "Arsenal", "different"),
        ("Arsenal", "Barcelona", "same league"),
    ],
)
def test_predict_teams_rejects_bad_pairs(home, away, message):
    response = client.post(
        "/predict/teams", json={"home_team": home, "away_team": away}
    )
    assert response.status_code == 422
    assert message in response.json()["detail"]
