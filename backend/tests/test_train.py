import numpy as np
import pandas as pd
from backend.pipeline.train import LABELS, ODDS, bookmaker_probs, make_features


def test_bookmaker_probs_follow_label_order():
    df = pd.DataFrame([dict(zip(ODDS, [1.3, 5.5, 10.0]), result="H")])
    X, _ = make_features(df)
    probs = bookmaker_probs(X)[0]
    assert LABELS[probs.argmax()] == "H"
    assert np.isclose(probs.sum(), 1)
