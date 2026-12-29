"""Reasons: why the model scored a transaction the way it did, as plain facts, and the template alert.

Everything here is plain code. This module never imports the LLM's package, so an app that only needs
reasons and the template (``demo_api.py``) runs without it. ``explanations.py`` builds on this and adds
the alerts an LLM writes; its docstring describes the whole pipeline.

The model's history is kept per card, so every fact about it says "on this card": the user may have
other cards. An alert raised by the large purchase rule has that rule's facts instead of the model's
(``large_purchase_reasons``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import xgboost

from fraud_detector.data import TIME_COLUMN
from fraud_detector.features import CATEGORIES

MAX_REASONS = 4
ON_THIS_CARD = " on this card"  # in every fact about the card's history

CATEGORY_NAMES = {
    "entertainment": "entertainment",
    "food_dining": "food and dining",
    "gas_transport": "gas and transport",
    "grocery_net": "online grocery",
    "grocery_pos": "in-store grocery",
    "health_fitness": "health and fitness",
    "home": "home",
    "kids_pets": "kids and pets",
    "misc_net": "miscellaneous online",
    "misc_pos": "miscellaneous in-store",
    "personal_care": "personal care",
    "shopping_net": "online shopping",
    "shopping_pos": "in-store shopping",
    "travel": "travel",
}
assert list(CATEGORY_NAMES) == CATEGORIES
# What the large purchase rule calls its categories (plaid.limit_category).
LIMIT_CATEGORY_NAMES = {
    "gas_transport": "fuel",
    "grocery": "grocery",
    "food_dining": "food and dining",
    "personal_care": "personal care",
    "health_fitness": "health and fitness",
    "entertainment": "entertainment",
    "kids_pets": "kids and pets",
    "misc": "miscellaneous or transport",  # holds parking, tolls, transit, taxis and car repairs too
    "shopping": "shopping",
    "home": "home",
    "travel": "travel",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# --- 1. How much did each feature move the score? ---------------------------------------------


def contributions(model: xgboost.XGBClassifier, features: pd.DataFrame) -> pd.DataFrame:
    """SHAP value of every feature for every row, in log-odds, plus a ``baseline`` column.

    A positive value pushed the score towards fraud. Each row sums to the model's raw score.
    """
    matrix = xgboost.DMatrix(features, enable_categorical=True)
    stop = getattr(model, "best_iteration", None)
    rounds = (0, stop + 1) if stop is not None else (0, 0)
    values = model.get_booster().predict(matrix, pred_contribs=True, iteration_range=rounds)
    return pd.DataFrame(values, index=features.index, columns=[*features.columns, "baseline"])


# --- 2. State each feature as a fact ----------------------------------------------------------


@dataclass(frozen=True)
class Reason:
    feature: str
    fact: str
    contribution: float  # push towards fraud in log-odds; 0 for a rule's facts, which are not the model's


def money(value: float) -> str:
    return f"${value:,.2f}"


def times(ratio: float) -> str:
    """'8.3 times' for a ratio of one or more, '63% of' for less."""
    return f"{ratio:.1f} times" if ratio >= 1 else f"{ratio * 100:.0f}% of"


def count_of(number: float, noun: str) -> str:
    return f"{int(number):,} {noun}" + ("" if int(number) == 1 else "s")


def clock_hour(hour: int) -> str:
    return f"{hour % 12 or 12} {'AM' if hour < 12 else 'PM'}"


def ordinal(number: int) -> str:
    suffix = "th" if 10 <= number % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def elapsed(days: float) -> str:
    if days >= 1:
        return count_of(round(days), "day")
    if days * 24 >= 1:
        return count_of(round(days * 24), "hour")
    return count_of(max(round(days * 24 * 60), 1), "minute")


def fact_for(feature: str, values: Mapping, to_the_day: bool) -> str | None:
    """One true sentence about this transaction's value of ``feature``, or None if there is nothing to say.

    ``to_the_day`` says which clock the history features were built on (see notebook 03): earlier
    calendar days only, or everything up to the second before the transaction.
    """
    value = values[feature]
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    category = CATEGORY_NAMES.get(str(values.get("category")), str(values.get("category")))
    last_day = "on the previous calendar day" if to_the_day else "in the 24 hours before this charge"
    last_week = "over the previous 7 calendar days" if to_the_day else "in the 7 days before this charge"

    match feature:
        # Base model features
        case "amount":
            return f"The charge was {money(value)}."
        case "category":
            return f"The charge was in the {category} category."
        case "payment_channel":
            return None if value == "unspecified" else f"The charge was made {value}."
        case "day_of_week":
            return f"The charge was made on a {WEEKDAYS[int(value)]}."
        case "is_weekend":
            return f"The charge was made on a {'weekend' if value else 'weekday'}."
        case "day_of_month":
            return f"The charge was made on the {ordinal(int(value))} of the month."
        case "hour":
            return f"The charge was made in the {clock_hour(int(value))} hour."
        # Personal layer: usual amount
        case "history_count":
            if value == 0:
                return "You have no earlier purchases on this card."
            return f"You have {count_of(value, 'earlier purchase')} on this card."
        case "amount_vs_usual":
            return f"The amount is {times(value)} your average earlier purchase on this card."
        case "amount_zscore":
            side = "above" if value >= 0 else "below"
            return (f"The amount is {abs(value):.1f} standard deviations {side} your average earlier purchase "
                    "on this card.")
        case "amount_vs_max":
            return f"The amount is {times(value)} your largest earlier purchase on this card."
        case "amount_vs_usual_in_category":
            return f"The amount is {times(value)} your average earlier {category} purchase on this card."
        # Personal layer: novelty
        case "is_new_merchant":
            return f"You have {'not ' if value else ''}paid this merchant on this card before."
        case "merchant_count":
            return f"You have paid this merchant {count_of(value, 'time')} on this card before."
        case "is_new_category":
            return (f"You have {'not ' if value else ''}made a purchase in the {category} category "
                    "on this card before.")
        case "category_share":
            return f"{value * 100:.0f}% of your earlier purchases on this card were in the {category} category."
        # Personal layer: recent spend
        case "spend_1d":
            return f"Your purchases on this card came to {money(value)} {last_day}."
        case "count_1d":
            return f"You made {count_of(value, 'purchase')} on this card {last_day}."
        case "spend_7d":
            return f"Your purchases on this card came to {money(value)} {last_week}."
        case "spend_1d_vs_usual":
            window = "on the previous calendar day" if to_the_day else "in the 24 hours before it"
            return (f"This charge plus your purchases on this card {window} comes to {times(value)} "
                    "your usual daily spend on this card.")
        case "days_since_last":
            return f"Your previous purchase on this card was {elapsed(value)} earlier."
    raise KeyError(f"no fact written for feature {feature!r}")


def top_reasons(
    values: Mapping, contribution: Mapping, to_the_day: bool, limit: int = MAX_REASONS
) -> list[Reason]:
    """The features that pushed this transaction hardest towards fraud, strongest first, as facts."""
    reasons = []
    pushed_up = {name: push for name, push in contribution.items() if name != "baseline" and push > 0}
    for feature in sorted(pushed_up, key=pushed_up.get, reverse=True):
        fact = fact_for(feature, values, to_the_day)
        if fact is not None:
            reasons.append(Reason(feature, fact, float(pushed_up[feature])))
        if len(reasons) == limit:
            break
    return reasons


def large_purchase_reasons(judged: Mapping) -> list[Reason]:
    """Why the large purchase rule raised an alert: its own facts, never the model's.

    ``judged`` is the purchase's row from ``scoring.judge_large_purchases``. The model did not flag these
    purchases, so its contributions would not explain them. The rule looks at all the cards in the
    request, so the facts say "on the cards we checked", not "on this card". A merchant is called new, or
    a channel unusual, only where the rule treated it so.
    """
    kind = LIMIT_CATEGORY_NAMES[judged["limit_category"]]
    largest = judged["largest_in_category"]
    if math.isnan(largest):
        facts = {"large_purchase_first_in_category": f"You have no earlier {kind} purchase on the cards we checked."}
    else:
        facts = {"large_purchase_multiple": f"The amount is {times(judged['amount'] / largest)} your largest earlier "
                                            f"{kind} purchase on the cards we checked."}
    if judged["new_merchant"]:
        facts["large_purchase_new_merchant"] = (
            "You have no earlier purchase under this merchant's name on the cards we checked.")
    if judged["unusual_channel"]:
        usual = "in store" if judged["channel"] == "online" else "online"
        facts["large_purchase_unusual_channel"] = (
            f"The charge was made {judged['channel']}, but {kind} purchases are usually made {usual}.")
    facts["large_purchase_limit"] = (
        f"The amount is at or above our ${judged['limit']:,.0f} limit for {kind} purchases like this one.")
    facts["large_purchase_rule"] = (
        "A rule about unusually large purchases flagged this charge. Its score alone did not.")
    return [Reason(feature, fact, contribution=0.0) for feature, fact in facts.items()]


def transaction_summary(amount: float, category: str, when: datetime, time_known: bool) -> str:
    """What the alert is about, e.g. 'A $977.01 online shopping charge on Sunday, June 21, 2020 in the 11 PM hour'."""
    summary = (
        f"A {money(amount)} {CATEGORY_NAMES.get(category, category)} charge on "
        f"{WEEKDAYS[when.weekday()]}, {when:%B} {when.day}, {when.year}"
    )
    return f"{summary} in the {clock_hour(when.hour)} hour" if time_known else summary


def reasons_for_alerts(flagged: pd.DataFrame, pushes: pd.DataFrame, to_the_day: bool) -> dict[int, list[Reason]]:
    """Top reasons for every flagged transaction, keyed by its row in the timeline.

    ``flagged`` holds the model inputs of the flagged transactions and ``pushes`` their ``contributions``.
    """
    return {
        row: top_reasons(flagged.loc[row].to_dict(), pushes.loc[row].to_dict(), to_the_day)
        for row in flagged.index
    }


def summary_for(timeline: pd.DataFrame, row: int, time_known: bool) -> str:
    """``transaction_summary`` of one row of the timeline."""
    return transaction_summary(
        timeline.at[row, "amt"], timeline.at[row, "category"], timeline.at[row, TIME_COLUMN], time_known)


# --- The template alert -----------------------------------------------------------------------


def template_alert(summary: str, reasons: list[Reason]) -> str:
    """The alert used when the LLM's text cannot be trusted or the LLM cannot be reached."""
    # The summary already gives the amount and category, so those two facts are not repeated.
    facts = [reason.fact for reason in reasons if reason.feature not in ("amount", "category")]
    return " ".join([f"{summary} was flagged for review.", *facts, "Please check whether you recognize this charge."])
