"""Evaluation: precision, recall and PR AUC, never accuracy.

The alert threshold is always chosen on the validation split, for a precision floor (90% unless
stated), and then applied unchanged to the test file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score
from xgboost import XGBClassifier

from fraud_detector.data import TIME_COLUMN
from fraud_detector.features import DATE_ONLY_FEATURES, FEATURE_GROUPS, PERSONAL_FEATURES
from fraud_detector.training import Dataset, train_model

PRECISION_FLOOR = 0.90


def scores(model: XGBClassifier, dataset: Dataset, features: list[str], clock: str | None, split: str) -> np.ndarray:
    """The model's fraud probability for every transaction in a split."""
    return model.predict_proba(dataset.design(features, clock, split))[:, 1]


def threshold_for_precision(y_true, y_score, floor: float) -> float | None:
    """The threshold with the most recall among those whose precision meets the floor, or None if none does."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    meets_floor = precision[:-1] >= floor
    if not meets_floor.any():
        return None
    best = np.argmax(np.where(meets_floor, recall[:-1], -1))
    return float(thresholds[best])


def at_threshold(y_true, y_score, threshold: float | None) -> dict:
    """Precision, recall and alert counts when everything scoring at or above the threshold is flagged."""
    if threshold is None:
        return {"precision": np.nan, "recall": np.nan, "alerts": 0, "true_alerts": 0}
    flagged = y_score >= threshold
    return {
        "precision": precision_score(y_true, flagged, zero_division=0),
        "recall": recall_score(y_true, flagged),
        "alerts": int(flagged.sum()),
        "true_alerts": int((flagged & (y_true == 1)).sum()),
    }


def baseline_result_row(y_test, test_scores, threshold: float | None) -> dict:
    """Test results at the chosen threshold, with the default 0.5 threshold for comparison."""
    chosen = at_threshold(y_test, test_scores, threshold)
    half = at_threshold(y_test, test_scores, 0.5)
    return {
        "PR AUC": average_precision_score(y_test, test_scores),
        "threshold": threshold,
        "precision @ floor": chosen["precision"],
        "recall @ floor": chosen["recall"],
        "alerts @ floor": chosen["alerts"],
        "true alerts @ floor": chosen["true_alerts"],
        "precision @ 0.5": half["precision"],
        "recall @ 0.5": half["recall"],
    }


def result_row(y_validation, validation_scores, y_test, test_scores, threshold: float | None) -> dict:
    """Test results at the chosen threshold, next to what that threshold gave on validation."""
    on_validation = at_threshold(y_validation, validation_scores, threshold)
    on_test = at_threshold(y_test, test_scores, threshold)
    return {
        "PR AUC": average_precision_score(y_test, test_scores),
        "threshold": threshold,
        "validation precision": on_validation["precision"],
        "validation recall": on_validation["recall"],
        "precision @ floor": on_test["precision"],
        "recall @ floor": on_test["recall"],
        "alerts @ floor": on_test["alerts"],
        "true alerts @ floor": on_test["true_alerts"],
        "false alerts @ floor": on_test["alerts"] - on_test["true_alerts"],
    }


def recall_at_floors(floors, y_validation, validation_scores: dict, y_test, test_scores: dict) -> pd.DataFrame:
    """Test precision and recall per model at each precision floor, one row per floor and model.

    ``validation_scores`` and ``test_scores`` map model name to scores.
    """
    floor_rows = []
    for floor in floors:
        for name in test_scores:
            threshold = threshold_for_precision(y_validation, validation_scores[name], floor)
            outcome = at_threshold(y_test, test_scores[name], threshold)
            floor_rows.append({"precision floor": floor, "model": name,
                               "test precision": outcome["precision"], "test recall": outcome["recall"]})
    return pd.DataFrame(floor_rows)


def split_summary(timeline: pd.DataFrame, dataset: Dataset, history_count: pd.Series | None = None) -> pd.DataFrame:
    """Period, size and fraud rate of each split. With ``history_count``, also its median per split."""
    summary = {}
    for split, where in dataset.rows.items():
        y = dataset.y[split]
        summary[split] = {
            "from": timeline[TIME_COLUMN].iloc[where].min(),
            "to": timeline[TIME_COLUMN].iloc[where].max(),
            "transactions": len(y),
            "fraud": int(y.sum()),
            "fraud_rate_%": round(y.mean() * 100, 3),
        }
        if history_count is not None:
            summary[split]["median history_count"] = int(history_count.iloc[where].median())
    return pd.DataFrame(summary).T


def gain_share(model: XGBClassifier, features: list[str]) -> pd.Series:
    """Each feature's share of total gain: the average improvement it brings when a tree splits on it."""
    gain = pd.Series(model.get_booster().get_score(importance_type="gain"))
    return (gain / gain.sum()).reindex(features).fillna(0)


def flagged_transactions(model: XGBClassifier, dataset: Dataset, features: list[str], clock: str | None,
                         floor: float = PRECISION_FLOOR) -> pd.DataFrame:
    """The test transactions the model flags, as model inputs, at the threshold chosen on validation."""
    threshold = threshold_for_precision(
        dataset.y["validation"], scores(model, dataset, features, clock, "validation"), floor)
    test = dataset.design(features, clock, "test")
    return test[model.predict_proba(test)[:, 1] >= threshold]


# --- Fraud-only cards: a dataset artefact ------------------------------------------------------


def on_fraud_only_card(timeline: pd.DataFrame) -> pd.Series:
    """Per transaction: does its card only ever commit fraud, leaving it no legitimate history?"""
    return timeline.groupby("cc_num")["is_fraud"].transform("mean") == 1


def results_by_card_kind(fraud_only_card: pd.Series, y_test: pd.Series, test_scores: dict, thresholds: dict) -> pd.DataFrame:
    """Test recall and precision per model, separately for fraud-only cards and cards with legitimate history.

    ``fraud_only_card`` is ``on_fraud_only_card`` restricted to the test rows.
    """
    kind_of_card = fraud_only_card.map({True: "fraud-only cards", False: "cards with legitimate history"})
    by_card = pd.DataFrame({"transactions": kind_of_card.value_counts(), "fraud": y_test.groupby(kind_of_card).sum()})
    by_card.index.name = None
    for name in test_scores:
        flagged = pd.Series(test_scores[name] >= thresholds[name], index=y_test.index)
        caught = (flagged & (y_test == 1)).groupby(kind_of_card).sum()
        by_card[f"recall: {name}"] = caught / by_card["fraud"]
        by_card[f"precision: {name}"] = caught / flagged.groupby(kind_of_card).sum()
    return by_card


# --- Ablation: which feature groups do the work? -----------------------------------------------


def feature_group_ablation(dataset: Dataset, results: pd.DataFrame, floor: float = PRECISION_FLOOR) -> pd.DataFrame:
    """Retrain the date-only model with one feature group added to the base features, and one removed from the full set.

    Each model gets its own threshold from validation. ``results`` supplies the two end points,
    "base, date only" and "base + personal, date only", which are already trained.
    """
    specs = {"base, date only": None}
    for group, features in FEATURE_GROUPS.items():
        specs[f"base + {group} only"] = (DATE_ONLY_FEATURES + features, "to the day")
    for group, features in FEATURE_GROUPS.items():
        kept = [feature for feature in PERSONAL_FEATURES if feature not in features]
        specs[f"all but {group}"] = (DATE_ONLY_FEATURES + kept, "to the day")
    specs["base + personal, date only"] = None

    ablation_rows = {}
    for name, spec in specs.items():
        if spec is None:
            ablation_rows[name] = results.loc[name]
            continue
        model = train_model(dataset, *spec)
        on_validation, on_test = scores(model, dataset, *spec, "validation"), scores(model, dataset, *spec, "test")
        threshold = threshold_for_precision(dataset.y["validation"], on_validation, floor)
        ablation_rows[name] = result_row(dataset.y["validation"], on_validation, dataset.y["test"], on_test, threshold)
    return pd.DataFrame(ablation_rows).T[["PR AUC", "precision @ floor", "recall @ floor", "false alerts @ floor"]]
