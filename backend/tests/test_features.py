import pandas as pd
import pytest
from backend.pipeline.features import (
    FORM_GROUPS,
    HALFLIFE,
    STATS,
    add_form,
    expected_shots,
    predicted_goals,
    upcoming_form,
)

FORM = [col for cols in FORM_GROUPS.values() for col in cols]
AVERAGES = [col for group in STATS for col in FORM_GROUPS[group]]


def matches(n: int = 8) -> pd.DataFrame:
    """Arsenal and Chelsea play each other n times, swapping home ground."""
    home_goals = [i % 4 for i in range(n)]
    away_goals = [(i * 3) % 5 for i in range(n)]
    return pd.DataFrame(
        {
            "match_id": [f"m{i}" for i in range(n)],
            "kickoff": pd.date_range("2025-08-15", periods=n, freq="7D"),
            "home_team": ["Arsenal" if i % 2 == 0 else "Chelsea" for i in range(n)],
            "away_team": ["Chelsea" if i % 2 == 0 else "Arsenal" for i in range(n)],
            "home_goals": home_goals,
            "away_goals": away_goals,
            "home_shots": [g * 2 + 9 for g in home_goals],
            "away_shots": [g * 2 + 7 for g in away_goals],
            "home_shots_on_target": [g + 2 for g in home_goals],
            "away_shots_on_target": [g + 1 for g in away_goals],
            "result": [
                "H" if h > a else "A" if h < a else "D"
                for h, a in zip(home_goals, away_goals)
            ],
        }
    )


def test_form_is_the_weighted_mean_of_earlier_matches():
    df = matches()
    form = add_form(df)
    # match 6: Arsenal is at home. In matches 0-5 it was home when i is even.
    goals = [df.home_goals[i] if i % 2 == 0 else df.away_goals[i] for i in range(6)]
    weights = [0.5 ** ((5 - i) / HALFLIFE) for i in range(6)]
    expected = sum(g * w for g, w in zip(goals, weights)) / sum(weights)
    assert form.loc[6, "home_form_goals_for"] == pytest.approx(expected)
    assert form.loc[:4, AVERAGES].isna().all().all()
    assert form.loc[5:, FORM].notna().all().all()


def test_form_does_not_use_the_match_itself_or_later_ones():
    df = matches()
    changed = df.copy()
    stats = [
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target",
    ]
    changed.loc[6:, stats] = 99
    changed.loc[6:, "result"] = "D"
    pd.testing.assert_frame_equal(
        add_form(df).loc[:6, FORM], add_form(changed).loc[:6, FORM]
    )


def test_row_order_does_not_matter():
    df = matches()
    shuffled = add_form(df.sample(frac=1, random_state=1)).sort_index()
    pd.testing.assert_frame_equal(add_form(df), shuffled)


def test_upcoming_form_matches_what_the_next_game_would_get():
    df = matches()
    upcoming = upcoming_form(
        df.loc[:6], "Chelsea", "Arsenal"
    )  # match 7 is Chelsea at home
    pd.testing.assert_series_equal(
        upcoming.iloc[0],
        add_form(df).loc[7, FORM],
        check_names=False,
        check_dtype=False,
    )


def test_upcoming_form_rejects_unknown_teams():
    with pytest.raises(ValueError, match="Spurs"):
        upcoming_form(matches(), "Arsenal", "Spurs")


def test_shots_against_a_strong_defence_count_more():
    def arsenal_after(opponent: str) -> float:
        # Wall allows few shots and Sieve many, then Arsenal gets 15 shots against one of them
        games = [("Leeds", "Wall", 5, 10), ("Leeds", "Sieve", 25, 10)] * 6
        games += [("Arsenal", opponent, 15, 10), ("Arsenal", "Leeds", None, None)]
        df = pd.DataFrame(
            games, columns=["home_team", "away_team", "home_shots", "away_shots"]
        )
        df["kickoff"] = pd.date_range("2025-08-15", periods=len(df), freq="7D")
        return expected_shots(df)["home_exp_shots"].iloc[-1]

    assert arsenal_after("Wall") > arsenal_after("Sieve")


def test_a_team_that_scores_more_gets_more_predicted_goals():
    games = [("Leeds", "Hull", 4, 0), ("Hull", "Leeds", 0, 1)] * 6
    games += [("Leeds", "Hull", None, None)]
    df = pd.DataFrame(
        games, columns=["home_team", "away_team", "home_goals", "away_goals"]
    )
    df["kickoff"] = pd.date_range("2025-08-15", periods=len(df), freq="7D")
    last = predicted_goals(df).iloc[-1]
    assert last["home_pred_goals"] > last["away_pred_goals"]
