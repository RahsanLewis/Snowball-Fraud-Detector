"""Scoring: save a trained model with its alert threshold and feature list, and score Plaid transactions.

The saved model is the date-only base + personal model: Plaid always gives a date, and a time of
day only for some banks. ``scripts/train_model.py`` trains and saves it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from fraud_detector.data import TIME_COLUMN
from fraud_detector.features import (
    CLOCKS, DATE_ONLY_FEATURES, PERSONAL_FEATURES, build_base_features, build_personal_features,
)
from fraud_detector.plaid import adapt_transactions

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DATE_ONLY_MODEL_DIR = MODELS_DIR / "base_personal_date_only"
DATE_ONLY_MODEL_FEATURES = DATE_ONLY_FEATURES + PERSONAL_FEATURES
DATE_ONLY_MODEL_CLOCK = "to the day"

MODEL_FILE, DETAILS_FILE = "model.json", "details.json"
SCORE_COLUMNS = ["transaction_id", "score", "alert", "not_enough_history"]

# The habit rule: no alert on a purchase like the ones the user already makes at that merchant.
HABIT_MIN_DAYS = 3  # earlier days with a similar purchase at the same merchant
HABIT_AMOUNT_RANGE = 0.5  # similar: within this share of the purchase's amount, either way
HABIT_MAX_AMOUNT = 100.0  # dollars; a larger purchase can always alert

# The large purchase rule: alert on a purchase far above the user's largest, at a merchant new to them.
LARGE_PURCHASE_MULTIPLE = 2.0  # at least this many times the user's largest earlier purchase
LARGE_PURCHASE_MIN_AMOUNT = 500.0  # dollars
LARGE_PURCHASE_MIN_DAYS = 60  # days since the user's first purchase; before that "largest" means little


@dataclass(frozen=True)
class SavedModel:
    """A trained model and what is needed to use it: its inputs, its history clock and its alert threshold."""

    model: XGBClassifier
    features: list[str]  # model inputs, in the order the model was trained on
    clock: str | None  # key of CLOCKS the history features are built on; None for no history
    threshold: float  # a transaction scoring at or above this is an alert, unless a rule stops it
    results: dict[str, Any]  # how the threshold was chosen and what it gave on the test file


def save_model(saved: SavedModel, directory: Path = DATE_ONLY_MODEL_DIR) -> Path:
    """Write the model and its details into ``directory`` and return it."""
    directory.mkdir(parents=True, exist_ok=True)
    saved.model.save_model(directory / MODEL_FILE)
    details = {"features": saved.features, "clock": saved.clock, "threshold": saved.threshold,
               "results": saved.results}
    (directory / DETAILS_FILE).write_text(json.dumps(details, indent=2) + "\n")
    return directory


def load_model(directory: Path = DATE_ONLY_MODEL_DIR) -> SavedModel:
    if not (directory / MODEL_FILE).is_file():
        raise FileNotFoundError(f"No saved model in {directory}. Run scripts/train_model.py first.")
    details = json.loads((directory / DETAILS_FILE).read_text())
    model = XGBClassifier(enable_categorical=True)
    model.load_model(directory / MODEL_FILE)
    return SavedModel(model, details["features"], details["clock"], details["threshold"], details["results"])


def model_inputs(timeline: pd.DataFrame, saved: SavedModel) -> pd.DataFrame:
    """The model's features for every transaction in a timeline sorted by time, plus ones it may not use."""
    inputs = build_base_features(timeline)
    if saved.clock is None:
        return inputs
    return pd.concat([inputs, build_personal_features(timeline, to_the_day=CLOCKS[saved.clock])], axis=1)


def score_timeline(timeline: pd.DataFrame, saved: SavedModel) -> pd.DataFrame:
    """A fraud score and an alert yes/no for every transaction in a timeline sorted by time.

    Each transaction is judged against the earlier transactions of the same card in the timeline.
    When the model uses history and the card has none (to the day: no transaction on an earlier
    calendar day), the transaction keeps its score but is never an alert, and ``not_enough_history``
    is true. In training every fraud with no history was on a fraud-only card, a simulator artefact,
    so the model scores ordinary first purchases as fraud.
    """
    if timeline.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS).astype(
            {"score": float, "alert": bool, "not_enough_history": bool})
    inputs = model_inputs(timeline, saved)
    not_enough_history = np.zeros(len(timeline), dtype=bool)
    if saved.clock is not None:
        not_enough_history = (inputs["history_count"] == 0).to_numpy()
    score = saved.model.predict_proba(inputs[saved.features])[:, 1]
    return pd.DataFrame(
        {
            "transaction_id": timeline["transaction_id"].to_numpy(),
            "score": score,
            "alert": (score >= saved.threshold) & ~not_enough_history,
            "not_enough_history": not_enough_history,
        }
    )


def matches_habit(timeline: pd.DataFrame, candidates: np.ndarray) -> np.ndarray:
    """Which of the ``candidates`` (a yes/no per row) are purchases the user makes habitually.

    ``timeline`` holds one user's purchases on all their cards. A purchase matches when it is at most
    HABIT_MAX_AMOUNT and the user paid the same ``merchant_name`` similar amounts on at least
    HABIT_MIN_DAYS different earlier days. Visits at other amounts, such as fuel at a station where
    the user buys lunch, neither count nor cancel the habit. Without a merchant name nothing matches.
    """
    matches = np.zeros(len(timeline), dtype=bool)
    amount, name = timeline["amt"].to_numpy(), timeline["merchant_name"]
    day = timeline[TIME_COLUMN].dt.floor("D").to_numpy()
    rows_at = timeline.groupby("merchant_name").indices  # leaves out rows with no name
    for row in np.flatnonzero(candidates & name.notna().to_numpy() & (amount <= HABIT_MAX_AMOUNT)):
        visits = rows_at[name.iloc[row]]
        # The tiny margin keeps an amount exactly on the limit inside it despite rounding.
        similar = np.abs(amount[visits] - amount[row]) <= HABIT_AMOUNT_RANGE * amount[row] + 1e-9
        matches[row] = len(np.unique(day[visits[similar & (day[visits] < day[row])]])) >= HABIT_MIN_DAYS
    return matches


def largest_earlier_purchase(timeline: pd.DataFrame) -> pd.Series:
    """The user's largest purchase on an earlier day, on any of their cards. Missing on their first day.

    ``timeline`` holds one user's purchases on all their cards, sorted by time.
    """
    day = timeline[TIME_COLUMN].dt.floor("D")
    return day.map(timeline["amt"].groupby(day).max().cummax().shift())


def is_large_purchase(timeline: pd.DataFrame) -> np.ndarray:
    """Which purchases are far larger than any the user made before, at a merchant they never paid (yes/no per row).

    ``timeline`` holds one user's purchases on all their cards, sorted by time. Only earlier days count
    as before. Without a ``merchant_name`` there is no telling whether the merchant is new, so nothing
    matches. The category plays no part.
    """
    day, name, amount = timeline[TIME_COLUMN].dt.floor("D"), timeline["merchant_name"], timeline["amt"]
    new_merchant = name.notna() & (day.groupby(name).transform("min") == day)
    enough_days = day - day.min() >= pd.Timedelta(days=LARGE_PURCHASE_MIN_DAYS)
    far_larger = amount >= LARGE_PURCHASE_MULTIPLE * largest_earlier_purchase(timeline)
    return (new_merchant & enough_days & far_larger & (amount >= LARGE_PURCHASE_MIN_AMOUNT)).to_numpy()


def score_plaid_transactions(transactions: list[dict[str, Any]], saved: SavedModel) -> pd.DataFrame:
    """A fraud score and an alert yes/no for each card purchase among a user's Plaid transactions.

    Pass the user's whole transaction history, not only the new ones: a purchase is judged against
    the earlier purchases on the same account. With none on an earlier day it is scored but never an
    alert, and ``not_enough_history`` is true.

    The habit rule then stops alerts on purchases that match the user's habit at that merchant, on
    any of their cards (see ``matches_habit``). ``habit_rule_applied`` is true only where it stopped
    an alert; the score is unchanged.

    Last, the large purchase rule raises an alert on a purchase the model did not flag when it is far
    larger than anything the user bought before and the merchant is new to them (see
    ``is_large_purchase``). ``large_purchase_rule_applied`` is true only where it raised the alert, so
    an alert can have a score below the threshold. It never overrides ``not_enough_history``.

    Transactions the adapter skips get no row. Rows are oldest first.

    An alert says the purchase was flagged, never that it is fraud.
    """
    if saved.clock not in (None, DATE_ONLY_MODEL_CLOCK):
        raise ValueError("Plaid transactions carry a date only, so the model's history must be built to the day.")
    timeline = adapt_transactions(transactions).timeline
    scored = score_timeline(timeline, saved)
    stopped = matches_habit(timeline, scored["alert"].to_numpy())
    # A habit needs earlier visits and a large purchase none, so the two rules never meet.
    raised = is_large_purchase(timeline) & ~scored["alert"].to_numpy() & ~scored["not_enough_history"].to_numpy()
    return scored.assign(alert=(scored["alert"] & ~stopped) | raised, habit_rule_applied=stopped,
                         large_purchase_rule_applied=raised)
