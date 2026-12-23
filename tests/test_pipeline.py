"""Tests for features, the time split and the threshold rule, on a small made-up timeline."""

import numpy as np
import pandas as pd
import pytest

from fraud_detector.evaluation import at_threshold, threshold_for_precision
from fraud_detector.explanations import CATEGORY_NAMES
from fraud_detector.features import (
    CATEGORIES,
    CLOCKS,
    PERSONAL_FEATURES,
    assert_blind_to_future,
    assert_matches_slow_rebuild,
    build_base_features,
    build_personal_features,
)
from fraud_detector.training import make_dataset, split_rows


@pytest.fixture(scope="module")
def timeline() -> pd.DataFrame:
    """600 transactions by 5 cards over 30 days, with repeats of the same second and the same day."""
    rng = np.random.default_rng(0)
    seconds = np.sort(rng.integers(0, 30 * 86_400, size=600))
    seconds[100:110] = seconds[100]  # ten transactions in the same second
    return pd.DataFrame(
        {
            "trans_date_trans_time": pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s"),
            "cc_num": rng.integers(1, 6, size=600),
            "merchant": rng.choice([f"merchant {n}" for n in range(8)], size=600),
            "category": rng.choice(CATEGORIES[:4], size=600),
            "amt": rng.gamma(2.0, 40.0, size=600).round(2),
            "is_fraud": rng.integers(0, 2, size=600),
        }
    )


@pytest.mark.parametrize("clock", CLOCKS)
def test_personal_features_match_the_slow_rebuild(timeline, clock):
    fast = build_personal_features(timeline, CLOCKS[clock])
    assert list(fast.columns) == PERSONAL_FEATURES
    assert assert_matches_slow_rebuild(timeline, fast, np.arange(len(timeline)), CLOCKS[clock]) == (600, 14)


@pytest.mark.parametrize("clock", CLOCKS)
def test_personal_features_do_not_change_when_the_future_is_cut_off(timeline, clock):
    full = build_personal_features(timeline, CLOCKS[clock])
    assert_blind_to_future(timeline, full, [1, 105, 333, 599], CLOCKS[clock])


@pytest.mark.parametrize("clock", CLOCKS)
def test_personal_features_ignore_the_labels(timeline, clock):
    relabelled = timeline.assign(is_fraud=1 - timeline["is_fraud"])
    pd.testing.assert_frame_equal(
        build_personal_features(timeline, CLOCKS[clock]), build_personal_features(relabelled, CLOCKS[clock])
    )


def test_the_slow_rebuild_check_fails_when_a_feature_sees_the_present(timeline):
    leaky = build_personal_features(timeline, to_the_day=False)
    leaky["history_count"] += 1  # as if each transaction counted itself
    with pytest.raises(AssertionError):
        assert_matches_slow_rebuild(timeline, leaky, np.arange(len(timeline)), to_the_day=False)


def test_base_features():
    frame = pd.DataFrame(
        {
            "trans_date_trans_time": pd.to_datetime(["2020-06-21 23:15:00", "2020-06-22 08:00:00"]),  # Sunday, Monday
            "category": ["shopping_net", "travel"],
            "amt": [977.01, 12.5],
        }
    )
    features = build_base_features(frame)
    assert features["amount"].tolist() == [977.01, 12.5]
    assert features["payment_channel"].tolist() == ["online", "unspecified"]
    assert features["day_of_week"].tolist() == [6, 0]
    assert features["is_weekend"].tolist() == [1, 0]
    assert features["day_of_month"].tolist() == [21, 22]
    assert features["hour"].tolist() == [23, 8]
    assert features["category"].cat.categories.tolist() == CATEGORIES


def test_every_category_has_a_name_for_alerts():
    assert list(CATEGORY_NAMES) == CATEGORIES


def test_split_is_by_time_with_the_test_file_last(timeline):
    assert split_rows(train_file_rows=400, timeline_rows=600) == {
        "train": slice(0, 340), "validation": slice(340, 400), "test": slice(400, 600),
    }
    base = build_base_features(timeline)
    personal = {"to the day": build_personal_features(timeline, to_the_day=True)}
    dataset = make_dataset(timeline, 400, base, personal)
    assert [len(dataset.y[split]) for split in ("train", "validation", "test")] == [340, 60, 200]
    assert dataset.design(["amount"], None, "test").index.tolist() == list(range(400, 600))
    assert dataset.design(["amount", "history_count"], "to the day", "validation").shape == (60, 2)


def test_threshold_is_the_lowest_score_that_meets_the_precision_floor():
    y_true = np.array([0, 0, 1, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.9])
    # Flagging from 0.3 up gives 4 of 5 right (80%); from 0.6 up gives 3 of 3.
    assert threshold_for_precision(y_true, y_score, floor=0.8) == pytest.approx(0.3)
    assert threshold_for_precision(y_true, y_score, floor=0.9) == pytest.approx(0.6)
    assert at_threshold(y_true, y_score, 0.6) == {"precision": 1.0, "recall": 0.75, "alerts": 3, "true_alerts": 3}


def test_no_threshold_when_the_floor_is_never_met():
    y_true, y_score = np.array([1, 0, 0]), np.array([0.2, 0.5, 0.9])
    assert threshold_for_precision(y_true, y_score, floor=0.9) is None
    assert np.isnan(at_threshold(y_true, y_score, None)["precision"])
