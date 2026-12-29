"""The demo's shopper: an invented person with six months of invented purchases on one card.

Everything here was made up from scratch for the public demo. The shops, amounts and dates come from
no real person, no real account and no dataset. The history and the date of the visitor's purchase
are fixed, so the same choices always get the same score.

Purchases are in the shape Plaid returns, so they go through the same adapter as real ones.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Any, Literal

Category = Literal["groceries", "restaurants", "gas", "shopping", "entertainment", "travel"]
Channel = Literal["online", "in store"]

HISTORY_START = datetime.date(2026, 1, 1)
PURCHASE_DATE = datetime.date(2026, 7, 1)  # the visitor's purchase; the history ends the day before
PURCHASE_ID = "demo purchase"
CARD = "demo card"

PLAID_CATEGORIES: dict[Category, tuple[str, str]] = {
    "groceries": ("FOOD_AND_DRINK", "FOOD_AND_DRINK_GROCERIES"),
    "restaurants": ("FOOD_AND_DRINK", "FOOD_AND_DRINK_RESTAURANT"),
    "gas": ("TRANSPORTATION", "TRANSPORTATION_GAS"),
    "shopping": ("GENERAL_MERCHANDISE", "GENERAL_MERCHANDISE_OTHER_GENERAL_MERCHANDISE"),
    "entertainment": ("ENTERTAINMENT", "ENTERTAINMENT_OTHER_ENTERTAINMENT"),
    "travel": ("TRAVEL", "TRAVEL_OTHER_TRAVEL"),
}


@dataclass(frozen=True)
class Routine:
    """Something the shopper buys again and again at one merchant."""

    category: Category
    channel: Channel
    first_day: int  # days after HISTORY_START
    every_days: int
    amounts: tuple[float, ...]  # used in turn, then from the start again


# One merchant for each category and channel: where "used before" sends the visitor's purchase.
USUAL_MERCHANTS: dict[tuple[Category, Channel], str] = {
    ("groceries", "in store"): "Example Grocer",
    ("groceries", "online"): "Example Grocery Delivery",
    ("restaurants", "in store"): "Example Diner",
    ("restaurants", "online"): "Example Takeout",
    ("gas", "in store"): "Example Gas Station",
    ("gas", "online"): "Example Fuel App",
    ("shopping", "in store"): "Example Department Store",
    ("shopping", "online"): "Example Web Shop",
    ("entertainment", "in store"): "Example Cinema",
    ("entertainment", "online"): "Example Streaming",
    ("travel", "in store"): "Example Train Station",
    ("travel", "online"): "Example Travel Site",
}
NEW_MERCHANT = "Example New Merchant"  # not in the history: where "not used before" sends it

ROUTINES = (
    Routine("groceries", "in store", 1, 5, (62.0, 48.0, 71.0, 55.0, 39.0)),
    Routine("groceries", "online", 9, 21, (54.0, 66.0, 47.0)),
    Routine("restaurants", "in store", 3, 6, (18.0, 27.0, 22.0, 34.0)),
    Routine("restaurants", "online", 6, 15, (24.0, 31.0, 28.0)),
    Routine("gas", "in store", 4, 10, (38.0, 42.0, 35.0)),
    # Snacks at the same gas station. The previous model scored these high however often they were made, so
    # they showed the habit rule at work. The model in use scores them low, and the rule has nothing to stop.
    Routine("gas", "in store", 7, 14, (9.0, 11.0, 8.0, 12.0)),
    Routine("gas", "online", 20, 45, (30.0, 36.0)),
    Routine("shopping", "in store", 12, 18, (45.0, 28.0, 64.0)),
    Routine("shopping", "online", 8, 13, (35.0, 52.0, 23.0, 41.0)),
    Routine("entertainment", "in store", 16, 24, (26.0, 33.0)),
    Routine("entertainment", "online", 14, 30, (15.0,)),
    Routine("travel", "in store", 25, 50, (58.0, 74.0)),
    Routine("travel", "online", 40, 70, (160.0, 210.0)),
)


def plaid_purchase(
    transaction_id: str, date: datetime.date, category: Category, channel: Channel, merchant: str, amount: float
) -> dict[str, Any]:
    primary, detailed = PLAID_CATEGORIES[category]
    return {
        "transaction_id": transaction_id,
        "account_id": CARD,
        "amount": amount,
        "date": date.isoformat(),
        "merchant_name": merchant,
        "payment_channel": channel,
        "personal_finance_category": {"primary": primary, "detailed": detailed},
    }


def shopper_history() -> list[dict[str, Any]]:
    """Every purchase the shopper made before the visitor's, all on earlier days."""
    history = []
    days = (PURCHASE_DATE - HISTORY_START).days
    for routine in ROUTINES:
        merchant = USUAL_MERCHANTS[routine.category, routine.channel]
        for visit, day in enumerate(range(routine.first_day, days, routine.every_days)):
            history.append(plaid_purchase(
                f"history {len(history)}", HISTORY_START + datetime.timedelta(days=day), routine.category,
                routine.channel, merchant, routine.amounts[visit % len(routine.amounts)]))
    return history


def visitor_purchase(category: Category, channel: Channel, used_before: bool, amount: float) -> dict[str, Any]:
    """The purchase a visitor chose, made by the shopper the day after the history ends."""
    merchant = USUAL_MERCHANTS[category, channel] if used_before else NEW_MERCHANT
    return plaid_purchase(PURCHASE_ID, PURCHASE_DATE, category, channel, merchant, amount)
