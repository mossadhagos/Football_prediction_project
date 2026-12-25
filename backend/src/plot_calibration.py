"""Reliability plot for the report: do 60% predictions win about 60% of the time?

Run from the project root: uv run python backend/src/plot_calibration.py
"""

import matplotlib.pyplot as plt
import pandas as pd
from backend.pipeline.features import add_form
from backend.pipeline.train import (
    STATS_FORM,
    VALID_SEASONS,
    load_data,
    make_features,
    split,
    train,
)
from sklearn.calibration import calibration_curve

df = add_form(load_data())
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (name, cols, use_odds) in zip(
    axes, [("odds model", None, True), ("stats model", STATS_FORM, False)]
):
    ys, ps = [], []
    for season in VALID_SEASONS:
        train_df, test_df = split(df, season)
        X, y = make_features(test_df, cols, use_odds)
        model = train(*make_features(train_df, cols, use_odds))
        ys.append(y)
        ps.append(pd.DataFrame(model.predict_proba(X), columns=model.classes_))
    y, p = pd.concat(ys, ignore_index=True), pd.concat(ps, ignore_index=True)
    for label in ["H", "D", "A"]:
        frac, mean = calibration_curve(
            y == label, p[label], n_bins=10, strategy="quantile"
        )
        ax.plot(mean, frac, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(title=name, xlabel="predicted probability")
axes[0].set_ylabel("observed frequency")
axes[0].legend()
fig.tight_layout()
fig.savefig("calibration.png", dpi=150)
print("Saved calibration.png")
