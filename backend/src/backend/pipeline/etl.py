import os
from pathlib import Path

import duckdb
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW_FILE = DATA_DIR / "raw" / "top5_leagues_combined.csv"
DB_PATH = Path(os.getenv("DUCKDB_PATH", DATA_DIR / "football.duckdb"))
TABLE = "matches"

LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}
COLUMNS = {
    "Div": "league_code",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    # full time / half time
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
    "HTHG": "ht_home_goals",
    "HTAG": "ht_away_goals",
    "HTR": "ht_result",
    # match stats
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_on_target",
    "AST": "away_shots_on_target",
    "HF": "home_fouls",
    "AF": "away_fouls",
    "HC": "home_corners",
    "AC": "away_corners",
    "HY": "home_yellows",
    "AY": "away_yellows",
    "HR": "home_reds",
    "AR": "away_reds",
    # 1X2 odds, opening (pre-match) market
    "B365H": "b365_home",
    "B365D": "b365_draw",
    "B365A": "b365_away",
    "PSH": "pinnacle_home",
    "PSD": "pinnacle_draw",
    "PSA": "pinnacle_away",
    "AvgH": "avg_home",
    "AvgD": "avg_draw",
    "AvgA": "avg_away",
    "MaxH": "max_home",
    "MaxD": "max_draw",
    "MaxA": "max_away",
    # 1X2 odds, closing market
    "B365CH": "b365_close_home",
    "B365CD": "b365_close_draw",
    "B365CA": "b365_close_away",
    "PSCH": "pinnacle_close_home",
    "PSCD": "pinnacle_close_draw",
    "PSCA": "pinnacle_close_away",
    "AvgCH": "avg_close_home",
    "AvgCD": "avg_close_draw",
    "AvgCA": "avg_close_away",
    # over/under 2.5 goals
    "Avg>2.5": "avg_over25",
    "Avg<2.5": "avg_under25",
    "AvgC>2.5": "avg_close_over25",
    "AvgC<2.5": "avg_close_under25",
    # asian handicap line
    "AHh": "ah_line",
}
LEGACY_FALLBACKS = {
    "AvgH": "BbAvH",
    "AvgD": "BbAvD",
    "AvgA": "BbAvA",
    "MaxH": "BbMxH",
    "MaxD": "BbMxD",
    "MaxA": "BbMxA",
    "Avg>2.5": "BbAv>2.5",
    "Avg<2.5": "BbAv<2.5",
    "AHh": "BbAHh",
}

REQUIRED = [
    "date",
    "league_code",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
]


def extract(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the raw csv and returns it unchanged."""
    print("Extracting raw data")
    return pd.read_csv(path, low_memory=False)


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    """transform dataset and propering it to be loaded to duckdb"""
    df = raw.copy()
    for new, old in LEGACY_FALLBACKS.items():
        if old in df.columns:
            df[new] = df[new].fillna(df[old]) if new in df.columns else df[old]

    # Kickoff timestamps. time is missing for older seasons -> date only"
    date = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    time = (
        pd.to_timedelta(df["Time"].fillna("00:00") + ":00")
        if "Time" in df
        else pd.Timedelta(0)
    )
    keep = [c for c in COLUMNS if c in df.columns]
    out = df[keep].rename(columns=COLUMNS)
    out.insert(0, "date", date.dt.date)
    out.insert(1, "kickoff", date + time)

    # the source marks each season by its start year; deriving it from the month
    # put July 2020 (post-COVID restart) matches into the wrong season
    out.insert(2, "season", df["season"].astype("int16"))
    out.insert(3, "league", out["league_code"].map(LEAGUES))

    for col in ["home_team", "away_team", "result", "ht_result"]:
        if col in out:
            out[col] = out[col].astype("string").str.strip()

    before = len(out)
    out = out.dropna(subset=REQUIRED)
    out = out.drop_duplicates(subset=["league_code", "date", "home_team", "away_team"])
    print(f"Dropped {before - len(out)} invalid/duplicate rows")

    for col in ["home_goals", "away_goals"]:
        out[col] = out[col].astype("int16")
    out["total_goals"] = out["home_goals"] + out["away_goals"]
    out["match_id"] = (
        out["league_code"]
        + "_"
        + out["date"].astype(str)
        + "_"
        + out["home_team"].str.replace(" ", "")
        + "_"
        + out["away_team"].str.replace(" ", "")
    )

    out = out.sort_values(["kickoff", "league_code", "home_team"]).reset_index(
        drop=True
    )
    cols = ["match_id"] + [c for c in out.columns if c != "match_id"]
    return out[cols]


def check(ok: bool, message: str) -> None:
    """Like assert, but not removed when Python runs with -O."""
    if not ok:
        raise ValueError(message)


def validate(df: pd.DataFrame) -> None:
    """Fail on broken data."""
    check(df["match_id"].is_unique, "match_id is not unique")
    check(df[REQUIRED].notna().all().all(), "null values in required columns")
    check(df["result"].isin(["H", "D", "A"]).all(), "unexpected results")
    expected = df["home_goals"].gt(df["away_goals"]).map({True: "H"})
    expected = expected.fillna(
        df["home_goals"].lt(df["away_goals"]).map({True: "A", False: "D"})
    )
    check((expected == df["result"]).all(), "result does not match the score")
    check(df["league"].notna().all(), "unknown league codes")

    count = df.groupby(["league_code", "season"]).size()
    latest = df["season"].max()
    for (league, season), n in count.items():
        if season < latest and n < 250:
            print(f"WARNING: {league} {season}/{season + 1} has only {n} matches")

    for league in df["league_code"].unique():
        seasons = set(count[league].index)
        missing = set(range(min(seasons), max(seasons) + 1)) - seasons
        for s in sorted(missing):
            print(f"WARNING: {league} season {s}/{s + 1} is missing")


def load(df: pd.DataFrame, db_path: Path = DB_PATH, table: str = TABLE) -> None:
    """Reaplace table in DuckDB with the cleaned data"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        con.register("df", df)
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM df")
        n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    print(f"Loaded {n} rows into {db_path.name}:{table}")


def run(raw_path: Path = RAW_FILE, db_path: Path = DB_PATH) -> pd.DataFrame:
    df = transform(extract(raw_path))
    validate(df)
    load(df, db_path)
    return df


if __name__ == "__main__":
    df = run()
    print(df.shape)
