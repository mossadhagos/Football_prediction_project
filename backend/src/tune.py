"""Try other settings for the stats model on the validation seasons only.

Run from the project root: uv run python backend/src/tune.py

It changes nothing by itself: if a setting wins, update the constants in
features.py / train.py and retrain, so the choice stays visible in the code.
"""

import itertools

import pandas as pd
from backend.pipeline.features import HALFLIFE, LEARNING_RATE, add_form
from backend.pipeline.train import (
    REPORTS,
    STATS_FORM,
    VALID_SEASONS,
    C,
    check_no_holdout,
    is_better,
    load_data,
    make_features,
    score_probs,
    select_form,
    split,
    train,
)

HALFLIVES = [5, 10, 15, 25]
LEARNING_RATES = [0.02, 0.04, 0.08]
CS = [0.1, 1.0, 10.0]


def season_losses(df: pd.DataFrame, cols: list[str], c: float) -> dict[int, float]:
    losses = {}
    for season in VALID_SEASONS:
        train_df, test_df = split(df, season)
        X, y = make_features(test_df, cols, use_odds=False)
        model = train(*make_features(train_df, cols, use_odds=False), c=c)
        losses[season] = score_probs(y, model.predict_proba(X))["log_loss"]
    return losses


def main() -> None:
    check_no_holdout()
    matches = load_data()

    # the same inputs train.py picks with the current settings
    cols = select_form(add_form(matches), STATS_FORM, use_odds=False)
    print(f"Tuning the stats model with {cols}")

    rows = []
    for halflife, rate in itertools.product(HALFLIVES, LEARNING_RATES):
        df = add_form(matches, halflife=halflife, learning_rate=rate)
        for c in CS:
            losses = season_losses(df, cols, c)
            rows.append({"halflife": halflife, "learning_rate": rate, "C": c} | losses)
            print(
                f"  halflife {halflife:>2}  rate {rate:.2f}  C {c:>4}  "
                f"mean log loss {sum(losses.values()) / len(losses):.4f}"
            )

    results = pd.DataFrame(rows)
    results["mean"] = results[VALID_SEASONS].mean(axis=1)
    results = results.sort_values("mean").reset_index(drop=True)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "tuning.csv", index=False)
    print(f"\nSaved every setting to {REPORTS / 'tuning.csv'}")

    current = results[
        (results["halflife"] == HALFLIFE)
        & (results["learning_rate"] == LEARNING_RATE)
        & (results["C"] == C)
    ].iloc[0]
    best = results.iloc[0]
    gain = current[VALID_SEASONS] - best[VALID_SEASONS]
    print(
        f"Current: halflife {HALFLIFE}, rate {LEARNING_RATE}, C {C}  "
        f"mean {current['mean']:.4f}"
    )
    print(
        f"Best:    halflife {best['halflife']:g}, rate {best['learning_rate']}, "
        f"C {best['C']}  mean {best['mean']:.4f}"
    )
    print(f"Gain per season: {gain.astype(float).round(4).tolist()}")
    if is_better(gain.astype(float)):
        print("-> better in every season and above noise: worth changing the constants")
    else:
        print("-> not a clear win: keep the current settings and report that")


if __name__ == "__main__":
    main()
