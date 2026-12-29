"""Plaid adapter: turn Plaid transactions into the timeline the features are built on.

Only card purchases are kept. Everything else (money in, transfers, loan and card payments, bank
fees, rent, refunds) is skipped: it is neither scored nor part of a user's history, because the
models were trained on card purchases alone.

Plaid's ``personal_finance_category`` is mapped onto the dataset's 14 categories. The spending
categories are the same in Plaid's v1 and v2 taxonomies, so one mapping serves both. Several
matches are weak; they are listed in the README's limits.

Plaid's ``payment_channel`` picks between a category's ``_net`` and ``_pos`` form, and is carried
through as ``channel`` for the large purchase rule. The model's own payment channel feature is still
read off the mapped category, as in training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from fraud_detector.data import TIME_COLUMN
from fraud_detector.features import CATEGORIES

# Plaid primary categories that are not card purchases. Matching on the primary also covers the
# detailed categories that differ between v1 and v2, which all sit under these.
SKIPPED_PRIMARIES = {
    "INCOME", "TRANSFER_IN", "TRANSFER_OUT", "LOAN_DISBURSEMENTS", "LOAN_PAYMENTS", "BANK_FEES",
}
# Rent is large and expected, so it would mostly cause false alerts.
SKIPPED_DETAILED = {"RENT_AND_UTILITIES_RENT"}

# Where each Plaid primary category goes. "grocery", "shopping" and "misc" are split into _net and
# _pos by the payment channel.
PRIMARY_TO_CATEGORY = {
    "ENTERTAINMENT": "entertainment",
    "FOOD_AND_DRINK": "food_dining",
    "GENERAL_MERCHANDISE": "shopping",
    "HOME_IMPROVEMENT": "home",
    "MEDICAL": "health_fitness",
    "PERSONAL_CARE": "personal_care",
    "GENERAL_SERVICES": "misc",
    "GOVERNMENT_AND_NON_PROFIT": "misc",
    "TRANSPORTATION": "gas_transport",
    "TRAVEL": "travel",
    "RENT_AND_UTILITIES": "home",
    "OTHER": "misc",
}
# Detailed categories that go somewhere other than their primary.
DETAILED_TO_CATEGORY = {
    "FOOD_AND_DRINK_GROCERIES": "grocery",
    "GENERAL_MERCHANDISE_CONVENIENCE_STORES": "grocery",
    "GENERAL_MERCHANDISE_PET_SUPPLIES": "kids_pets",
    "GENERAL_MERCHANDISE_TOBACCO_AND_VAPE": "misc",
    "MEDICAL_VETERINARY_SERVICES": "kids_pets",
    "PERSONAL_CARE_GYMS_AND_FITNESS_CENTERS": "health_fitness",
    "GENERAL_SERVICES_AUTOMOTIVE": "gas_transport",
    "GENERAL_SERVICES_CHILDCARE": "kids_pets",
}
SPLIT_BY_CHANNEL = {"grocery", "shopping", "misc"}
# With no usable channel a purchase counts as in store, except at these.
ONLINE_WITHOUT_A_CHANNEL = {"GENERAL_MERCHANDISE_ONLINE_MARKETPLACES"}

# The only purchases the large purchase rule judges as fuel. The rest of gas_transport (parking, tolls,
# transit, taxis, car repairs) can normally cost more, so the rule judges it as misc.
FUEL_DETAILED = {"TRANSPORTATION_GAS"}

# Why a transaction was skipped.
NOT_A_CARD_PURCHASE = "not a card purchase"
RENT = "rent"
NOT_A_CHARGE = "amount of zero or below"
REPLACED_BY_POSTED = "pending, replaced by its posted transaction"
UNRECOGNISED_CATEGORY = "unrecognised category"

TIMELINE_COLUMNS = [
    "transaction_id", TIME_COLUMN, "cc_num", "merchant", "merchant_name", "category", "limit_category", "channel",
    "amt", "confidence_level",
]
SKIPPED_COLUMNS = ["transaction_id", "reason", "plaid_category"]


@dataclass(frozen=True)
class AdaptedTransactions:
    """Plaid transactions split into those the models can judge and those they cannot."""

    timeline: pd.DataFrame  # card purchases, oldest first, in the columns the features read
    skipped: pd.DataFrame  # one row per transaction left out, with the reason


def map_category(primary: str | None, detailed: str | None, payment_channel: str | None) -> tuple[str | None, str]:
    """The dataset category for a Plaid category, or ``(None, reason)`` when the transaction is skipped.

    A transaction Plaid gave no category goes to ``misc``. A primary category this module has never
    seen is skipped, so a change to Plaid's list shows up in the skipped transactions.
    """
    if primary in SKIPPED_PRIMARIES:
        return None, NOT_A_CARD_PURCHASE
    if detailed in SKIPPED_DETAILED:
        return None, RENT
    if primary is None and detailed is None:
        family = "misc"
    elif detailed in DETAILED_TO_CATEGORY:
        family = DETAILED_TO_CATEGORY[detailed]
    elif primary in PRIMARY_TO_CATEGORY:
        family = PRIMARY_TO_CATEGORY[primary]
    else:
        return None, UNRECOGNISED_CATEGORY
    if family not in SPLIT_BY_CHANNEL:
        return family, ""
    if payment_channel == "online":
        online = True
    elif payment_channel == "in store":
        online = False
    else:
        online = detailed in ONLINE_WITHOUT_A_CHANNEL
    return family + ("_net" if online else "_pos"), ""


def limit_category(category: str, detailed: str | None = None) -> str:
    """The row of the large purchase rule's limits for a dataset category: online and in store share one."""
    if category == "gas_transport" and detailed not in FUEL_DETAILED:
        return "misc"
    return category.removesuffix("_net").removesuffix("_pos")


def adapt_transactions(transactions: list[dict[str, Any]]) -> AdaptedTransactions:
    """Plaid transactions as a timeline for ``build_base_features`` and ``build_personal_features``.

    Each transaction is a dict in the shape Plaid returns. The timeline has one row per card
    purchase, sorted by date, and carries ``transaction_id`` through. Plaid's ``account_id`` stands
    in for the card number and the merchant's name groups history; neither is a model input.
    ``merchant`` falls back to the raw description when Plaid names no merchant; ``merchant_name``
    is Plaid's own name or missing, for the alert rules, which must not run on a raw description.
    ``limit_category`` and ``channel`` are for the large purchase rule; ``channel`` is "online",
    "in store" or missing when Plaid does not say. None of the three is a model input.

    The date is the day the purchase was authorised, or the day it posted when Plaid has no
    authorisation date. There is no time of day, so build history with ``to_the_day=True``.

    A pending transaction is dropped when a posted one's ``pending_transaction_id`` points to it:
    Plaid gives the two different ids, and keeping both would count one purchase twice.

    Skipped transactions are returned separately and are absent from the timeline, which keeps them
    out of every history feature.
    """
    replaced = {transaction.get("pending_transaction_id") for transaction in transactions} - {None}
    kept, skipped = [], []
    for transaction in transactions:
        plaid_category = transaction.get("personal_finance_category") or {}
        primary, detailed = plaid_category.get("primary"), plaid_category.get("detailed")
        if transaction["transaction_id"] in replaced:
            category, reason = None, REPLACED_BY_POSTED
        else:
            category, reason = map_category(primary, detailed, transaction.get("payment_channel"))
        # Plaid gives money leaving the account a positive amount. Refunds and credits are negative.
        if category is not None and not transaction["amount"] > 0:
            category, reason = None, NOT_A_CHARGE
        if category is None:
            skipped.append((transaction["transaction_id"], reason, detailed or primary))
            continue
        kept.append(
            (
                transaction["transaction_id"],
                transaction.get("authorized_date") or transaction["date"],
                transaction["account_id"],
                transaction.get("merchant_name") or transaction.get("name"),
                (transaction.get("merchant_name") or "").strip() or None,
                category,
                limit_category(category, detailed),
                channel if (channel := transaction.get("payment_channel")) in ("online", "in store") else None,
                float(transaction["amount"]),
                plaid_category.get("confidence_level"),
            )
        )

    timeline = pd.DataFrame(kept, columns=TIMELINE_COLUMNS)
    timeline[TIME_COLUMN] = pd.to_datetime(timeline[TIME_COLUMN]).astype("datetime64[ns]")
    timeline["amt"] = timeline["amt"].astype(float)
    timeline = timeline.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)
    assert timeline["category"].isin(CATEGORIES).all()
    return AdaptedTransactions(timeline, pd.DataFrame(skipped, columns=SKIPPED_COLUMNS))
