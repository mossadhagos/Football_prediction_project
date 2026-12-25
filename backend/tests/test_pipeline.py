import pandas as pd
import pytest
from backend.pipeline.etl import transform, validate


def good_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [
                "E0_2025-08-15_Arsenal_Chelsea",
                "E0_2025-08-16_Super_Everton",
            ],
            "date": ["2025-08-15", "2025-08-16"],
            "league_code": ["E0", "E0"],
            "league": ["Premier League", "Premier League"],
            "season": [2025, 2025],
            "home_team": ["Arsenal", "Spurs"],
            "away_team": ["Chelsea", "Everton"],
            "home_goals": [2, 1],
            "away_goals": [1, 1],
            "result": ["H", "D"],
        }
    )


def test_valid_data():
    validate(good_df())


def test_wrong_result_fails():
    df = good_df()
    df.loc[0, "result"] = "A"
    with pytest.raises(ValueError):
        validate(df)


def test_wrong_match_id_fails():
    df = good_df()
    df.loc[1, "match_id"] = df.loc[0, "match_id"]
    with pytest.raises(ValueError):
        validate(df)


def test_missing_home_goal_fails():
    df = good_df()
    df.loc[0, "home_goals"] = None
    with pytest.raises(ValueError):
        validate(df)


def test_invalid_result_fails():
    df = good_df()
    df.loc[0, "result"] = "X"
    with pytest.raises(ValueError):
        validate(df)


def test_wrong_league_fails():
    df = good_df()
    df.loc[0, "league"] = None
    with pytest.raises(ValueError):
        validate(df)


def test_season_comes_from_the_source():
    raw = pd.DataFrame(
        {
            "Div": ["E0"],
            "Date": ["15/07/2020"],
            "Time": ["20:00"],
            "HomeTeam": ["Arsenal"],
            "AwayTeam": ["Chelsea"],
            "FTHG": [2],
            "FTAG": [1],
            "FTR": ["H"],
            "season": [2019],
        }
    )
    assert transform(raw)["season"].iloc[0] == 2019  # July 2020 is still 2019/20
