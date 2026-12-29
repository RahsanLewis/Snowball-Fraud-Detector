"""Unrealistic patterns in Sparkov: which frauds are too easy to spot, and how much a model leans on them.

Two are treated as the most unrealistic, and results are also reported without them:

- cards that only ever commit fraud, which hold every fraud with no history, and
- gas fraud, which is always $6 to $25 while normal gas purchases start at $17.

Others remain in the data. The largest is in-store grocery fraud, always $237 to $398.

Everything here works on the dataset, never on a user's transactions. Notebook 05 shows the results.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from fraud_detector.evaluation import on_fraud_only_card
from fraud_detector.features import build_personal_features, payment_channel
from fraud_detector.plaid import limit_category
from fraud_detector.scoring import SavedModel, judge_large_purchases, matches_habit, score_timeline

RULES = ("no-history rule", "habit rule", "category limits")


def has_unrealistic_pattern(rows: pd.DataFrame) -> pd.Series:
    """Which rows show one of the two most unrealistic patterns.

    Pass every row that may be looked at, and no others: whether a card only commits fraud is read off
    the labels of ``rows``.
    """
    return on_fraud_only_card(rows) | is_gas_fraud(rows)


def is_gas_fraud(rows: pd.DataFrame) -> pd.Series:
    return (rows["category"] == "gas_transport") & (rows["is_fraud"] == 1)


def fraud_amount_ranges(rows: pd.DataFrame) -> pd.DataFrame:
    """Per category: where fraud amounts lie, and how much of the spending inside that range is fraud.

    The range is the middle 98% of fraud amounts, so a stray value does not stretch it.
    """
    table = {}
    for category, group in rows.groupby("category"):
        amount, fraud = group["amt"], group["is_fraud"] == 1
        low, high = amount[fraud].quantile([0.01, 0.99])
        inside = amount.between(low, high)
        table[category] = {
            "frauds": int(fraud.sum()), "lowest fraud $": amount[fraud].min(), "highest fraud $": amount[fraud].max(),
            "middle 98% from $": round(low), "to $": round(high),
            "% of normal purchases inside": round((inside & ~fraud).sum() / (~fraud).sum() * 100, 2),
            "% of purchases inside that are fraud": round((inside & fraud).sum() / inside.sum() * 100, 1),
        }
    return pd.DataFrame(table).T.sort_values("% of purchases inside that are fraud", ascending=False)


# --- What if only one thing about a purchase changed? -----------------------------------------


def with_amount(inputs: pd.DataFrame, amount: float) -> pd.DataFrame:
    """The same purchases and histories at another amount, with every feature that depends on it recalculated.

    A z-score of exactly zero cannot be undone, so it becomes missing.
    """
    changed, old = inputs.copy(), inputs["amount"]
    changed["amount"] = float(amount)
    for name in ("amount_vs_usual", "amount_vs_max", "amount_vs_usual_in_category"):
        changed[name] = inputs[name] * amount / old
    usual = old / inputs["amount_vs_usual"]
    spread = (old - usual) / inputs["amount_zscore"].where(inputs["amount_zscore"] != 0)
    changed["amount_zscore"] = (amount - usual) / spread
    usual_daily_spend = (old + inputs["spend_1d"]) / inputs["spend_1d_vs_usual"]
    changed["spend_1d_vs_usual"] = (amount + inputs["spend_1d"]) / usual_daily_spend
    return changed


def as_first_purchase(rows: pd.DataFrame) -> pd.DataFrame:
    """The personal layer features each purchase would have if it were the first on its card."""
    alone = rows.assign(cc_num=np.arange(len(rows)))
    return build_personal_features(alone, to_the_day=True)


def alert_rate(saved: SavedModel, inputs: pd.DataFrame) -> float:
    """Percentage of purchases the model alone would flag."""
    return float((saved.model.predict_proba(inputs[saved.features])[:, 1] >= saved.threshold).mean() * 100)


# --- Alerts with the rules applied ------------------------------------------------------------


def as_adapted(timeline: pd.DataFrame) -> pd.DataFrame:
    """The dataset's timeline with the columns the alert rules read, as the Plaid adapter would give them.

    The dataset has no channel for most categories and cannot tell fuel from other transport, so all
    ``gas_transport`` is judged as fuel.
    """
    channel = payment_channel(timeline["category"]).astype(object)
    return timeline.assign(
        transaction_id=timeline.index, merchant_name=timeline["merchant"],
        limit_category=[limit_category(category, "TRANSPORTATION_GAS") for category in timeline["category"]],
        channel=channel.where(channel != "unspecified", None),
    )


def large_purchases(adapted: pd.DataFrame) -> np.ndarray:
    """``judge_large_purchases`` for every cardholder. It does not depend on the model."""
    large = np.zeros(len(adapted), dtype=bool)
    for rows in adapted.groupby("cc_num").indices.values():
        large[rows] = judge_large_purchases(adapted.iloc[rows].reset_index(drop=True))["large"]
    return large


def alerts_with_rules(adapted: pd.DataFrame, saved: SavedModel, large: np.ndarray,
                      without: Collection[str] = ()) -> np.ndarray:
    """The final alerts, as ``score_plaid_transactions`` decides them, for every cardholder.

    ``large`` comes from ``large_purchases``. ``without`` names RULES to switch off.
    """
    assert set(without) <= set(RULES), without
    scored = score_timeline(adapted, saved)
    has_history = ~scored["not_enough_history"].to_numpy()
    alert = scored["score"].to_numpy() >= saved.threshold
    allowed = np.ones(len(adapted), dtype=bool) if "no-history rule" in without else has_history
    alert &= allowed
    model_alert = alert.copy()
    if "habit rule" not in without:
        for rows in adapted.iloc[np.flatnonzero(alert)]["cc_num"].drop_duplicates().map(
                adapted.groupby("cc_num").indices):
            alert[rows] &= ~matches_habit(adapted.iloc[rows].reset_index(drop=True), alert[rows])
    if "category limits" not in without:
        alert |= large & allowed & ~model_alert
    return alert


def alert_results(timeline: pd.DataFrame, alert: np.ndarray, normal_users: int) -> dict[str, float]:
    """Precision, recall and false alerts of the final alerts on ``timeline``."""
    fraud = (timeline["is_fraud"] == 1).to_numpy()
    caught, false = int((alert & fraud).sum()), int((alert & ~fraud).sum())
    return {
        "precision %": round(caught / (caught + false) * 100, 1), "recall %": round(caught / fraud.sum() * 100, 1),
        "frauds": int(fraud.sum()), "frauds caught": caught, "false alerts": false,
        "false alerts per user": round(false / normal_users, 3),
    }


def compare_models(timeline: pd.DataFrame, alerts: dict[str, np.ndarray], fraud_only: pd.Series) -> pd.DataFrame:
    """``alert_results`` per model on one split, as it is and without the two most unrealistic patterns.

    ``fraud_only`` says which rows are on a fraud-only card. Users are those with at least one normal purchase.
    """
    users = timeline.loc[~fraud_only, "cc_num"].nunique()
    kept = ~(fraud_only | is_gas_fraud(timeline))
    table = {}
    for name, alert in alerts.items():
        table["original", name] = alert_results(timeline, alert, users)
        table["without the two patterns", name] = alert_results(timeline[kept], alert[kept.to_numpy()], users)
    return pd.DataFrame(table).T.sort_index(level=0, sort_remaining=False)
