"""Scoring: save a trained model with its alert threshold and feature list, and score Plaid transactions.

The saved model is the date-only base + personal model: Plaid always gives a date, and a time of
day only for some banks. ``scripts/train_model.py`` trains and saves it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from xgboost import XGBClassifier

from fraud_detector.features import (
    CLOCKS, DATE_ONLY_FEATURES, PERSONAL_FEATURES, build_base_features, build_personal_features,
)
from fraud_detector.plaid import adapt_transactions

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DATE_ONLY_MODEL_DIR = MODELS_DIR / "base_personal_date_only"
DATE_ONLY_MODEL_FEATURES = DATE_ONLY_FEATURES + PERSONAL_FEATURES
DATE_ONLY_MODEL_CLOCK = "to the day"

MODEL_FILE, DETAILS_FILE = "model.json", "details.json"
SCORE_COLUMNS = ["transaction_id", "score", "alert"]


@dataclass(frozen=True)
class SavedModel:
    """A trained model and what is needed to use it: its inputs, its history clock and its alert threshold."""

    model: XGBClassifier
    features: list[str]  # model inputs, in the order the model was trained on
    clock: str | None  # key of CLOCKS the history features are built on; None for no history
    threshold: float  # a transaction scoring at or above this is an alert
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


def score_timeline(timeline: pd.DataFrame, saved: SavedModel) -> pd.DataFrame:
    """A fraud score and an alert yes/no for every transaction in a timeline sorted by time.

    Each transaction is judged against the earlier transactions of the same card in the timeline.
    """
    if timeline.empty:
        return pd.DataFrame({"transaction_id": [], "score": pd.Series(dtype=float), "alert": pd.Series(dtype=bool)})
    inputs = build_base_features(timeline)
    if saved.clock is not None:
        history = build_personal_features(timeline, to_the_day=CLOCKS[saved.clock])
        inputs = pd.concat([inputs, history], axis=1)
    score = saved.model.predict_proba(inputs[saved.features])[:, 1]
    return pd.DataFrame(
        {"transaction_id": timeline["transaction_id"].to_numpy(), "score": score, "alert": score >= saved.threshold}
    )


def score_plaid_transactions(transactions: list[dict[str, Any]], saved: SavedModel) -> pd.DataFrame:
    """A fraud score and an alert yes/no for each card purchase among a user's Plaid transactions.

    Pass the user's whole transaction history, not only the new ones: a purchase is judged against
    the user's earlier purchases, and with none it is judged with no history. Transactions the
    adapter skips get no row. Rows are oldest first.

    An alert says the purchase was flagged, never that it is fraud.
    """
    if saved.clock not in (None, DATE_ONLY_MODEL_CLOCK):
        raise ValueError("Plaid transactions carry a date only, so the model's history must be built to the day.")
    return score_timeline(adapt_transactions(transactions).timeline, saved)
