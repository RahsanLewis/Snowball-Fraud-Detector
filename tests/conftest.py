"""Fixtures shared by the scoring and API tests: a small made-up timeline and a model trained on it."""

import numpy as np
import pandas as pd
import pytest

from fraud_detector.evaluation import scores, threshold_for_precision
from fraud_detector.features import CATEGORIES, CLOCKS, build_base_features, build_personal_features
from fraud_detector.scoring import DATE_ONLY_MODEL_CLOCK, DATE_ONLY_MODEL_FEATURES, SavedModel
from fraud_detector.training import make_dataset, train_model


@pytest.fixture(scope="session")
def labelled_timeline() -> pd.DataFrame:
    """3,000 transactions by 20 cards over 200 days. Every charge of $400 or more is labelled fraud."""
    rng = np.random.default_rng(0)
    amount = rng.gamma(2.0, 40.0, size=3000).round(2)
    amount[rng.random(3000) < 0.05] += 400
    return pd.DataFrame(
        {
            "transaction_id": [f"t{n}" for n in range(3000)],
            "trans_date_trans_time": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(np.sort(rng.integers(0, 200, size=3000)), unit="D"),
            "cc_num": rng.integers(1, 21, size=3000),
            "merchant": rng.choice([f"merchant {n}" for n in range(30)], size=3000),
            "category": rng.choice(CATEGORIES, size=3000),
            "amt": amount,
            "is_fraud": (amount >= 400).astype(int),
        }
    )


@pytest.fixture(scope="session")
def saved(labelled_timeline) -> SavedModel:
    """A small model trained the way the real one is: same features, clock and settings."""
    features, clock = DATE_ONLY_MODEL_FEATURES, DATE_ONLY_MODEL_CLOCK
    history = {clock: build_personal_features(labelled_timeline, to_the_day=CLOCKS[clock])}
    dataset = make_dataset(labelled_timeline, 2400, build_base_features(labelled_timeline), history)
    model = train_model(dataset, features, clock)
    threshold = threshold_for_precision(
        dataset.y["validation"], scores(model, dataset, features, clock, "validation"), 0.9)
    return SavedModel(model, features, clock, threshold, {"precision floor": 0.9})
