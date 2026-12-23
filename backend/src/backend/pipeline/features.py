import numpy as np
import pandas as pd

HALFLIFE = 15  # a match 15 games ago counts half as much as the last one
MIN_MATCHES = 5  # fewer earlier matches than this gives NaN
LEARNING_RATE = 0.04  # how far one match moves a team's shot ratings

# stats per group, so train.py can test one group at a time
STATS = {
    "points": ["points"],
    "goals": ["goals_for", "goals_against"],
    "shots_on_target": ["sot_for", "sot_against"],
}
# the column names add_form creates, e.g. "home_form_points"
FORM_GROUPS = {
    group: [f"{side}_form_{stat}" for side in ("home", "away") for stat in stats]
    for group, stats in STATS.items()
}
FORM_GROUPS["expected_shots"] = ["home_exp_shots", "away_exp_shots"]


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, so home and away games count together."""
    sides = []
    for side, other, win in [("home", "away", "H"), ("away", "home", "A")]:
        sides.append(pd.DataFrame({
            "match_id": df["match_id"],
            "kickoff": df["kickoff"],
            "side": side,
            "team": df[f"{side}_team"],
            "points": df["result"].map({win: 3, "D": 1}).fillna(0),
            "goals_for": df[f"{side}_goals"],
            "goals_against": df[f"{other}_goals"],
            "sot_for": df[f"{side}_shots_on_target"],
            "sot_against": df[f"{other}_shots_on_target"],
        }))
    return pd.concat(sides).sort_values(["team", "kickoff"]).reset_index(drop=True)


def expected_shots(df: pd.DataFrame) -> pd.DataFrame:
    """Shots each side should get, given its attack and the opponent's defence.

    Every team has an attack and a defence rating in shots above or below average.
    After a match both teams move towards what happened compared to what was expected,
    so 15 shots against a strong defence raises the attack more than 15 against a weak one.
    The expected shots are stored before the match updates the ratings, so nothing leaks.
    """
    df = df.sort_values("kickoff")
    attack: dict[str, float] = {}
    concede: dict[str, float] = {}
    home_sum = away_sum = played = 0
    rows = []
    for home, away, home_shots, away_shots in zip(
        df["home_team"], df["away_team"], df["home_shots"], df["away_shots"]
    ):
        # league-wide averages over earlier matches only
        home_exp = home_sum / played + attack.get(home, 0) + concede.get(away, 0) if played else np.nan
        away_exp = away_sum / played + attack.get(away, 0) + concede.get(home, 0) if played else np.nan
        rows.append((home_exp, away_exp))
        if pd.isna(home_shots) or pd.isna(away_shots):
            continue
        if played:
            home_step = LEARNING_RATE * (home_shots - home_exp)
            away_step = LEARNING_RATE * (away_shots - away_exp)
            attack[home] = attack.get(home, 0) + home_step
            concede[away] = concede.get(away, 0) + home_step
            attack[away] = attack.get(away, 0) + away_step
            concede[home] = concede.get(home, 0) + away_step
        home_sum, away_sum, played = home_sum + home_shots, away_sum + away_shots, played + 1
    return pd.DataFrame(rows, index=df.index, columns=FORM_GROUPS["expected_shots"])


def add_form(df: pd.DataFrame) -> pd.DataFrame:
    """Add each team's average over its previous matches, recent ones counting more,
    and the opponent-adjusted expected shots.

    shift(1) leaves out the match itself, otherwise its result would leak in.
    Teams with fewer than MIN_MATCHES earlier matches get NaN.
    """
    long = to_long(df)
    form_cols = []
    for stats in STATS.values():
        for stat in stats:
            long[f"form_{stat}"] = long.groupby("team")[stat].transform(
                lambda s: s.shift(1).ewm(halflife=HALFLIFE, min_periods=MIN_MATCHES).mean()
            )
            form_cols.append(f"form_{stat}")
    out = df.copy()
    for side in ("home", "away"):
        form = long[long["side"] == side].set_index("match_id")[form_cols]
        out = out.join(form.add_prefix(f"{side}_"), on="match_id", validate="one_to_one")
    return out.join(expected_shots(df))


def upcoming_form(df: pd.DataFrame, home_team: str, away_team: str) -> pd.DataFrame:
    """Form columns (one row) for a match that has not been played yet."""
    known = set(df["home_team"]) | set(df["away_team"])
    unknown = [team for team in (home_team, away_team) if team not in known]
    if unknown:
        raise ValueError(f"No earlier matches for: {', '.join(unknown)}")
    fixture = pd.DataFrame([{
        "match_id": "upcoming",
        "kickoff": df["kickoff"].max() + pd.Timedelta(days=1),
        "home_team": home_team,
        "away_team": away_team,
    }])
    form_cols = [col for cols in FORM_GROUPS.values() for col in cols]
    return add_form(pd.concat([df, fixture], ignore_index=True)).tail(1)[form_cols]
