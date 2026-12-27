"""Tests for the Plaid adapter, on made-up transactions only."""

import pandas as pd
import pytest

from fraud_detector.features import CATEGORIES, DATE_ONLY_FEATURES, build_base_features, build_personal_features
from fraud_detector.plaid import (
    NOT_A_CARD_PURCHASE,
    NOT_A_CHARGE,
    REPLACED_BY_POSTED,
    RENT,
    UNRECOGNISED_CATEGORY,
    adapt_transactions,
    map_category,
)

# Plaid's v2 personal finance categories (18 primary, 127 detailed), as published on 2026-12-23.
PLAID_V2 = {
    "INCOME": ["CHILD_SUPPORT", "CONTRACTOR", "DIVIDENDS", "GIG_ECONOMY", "INTEREST_EARNED", "LONG_TERM_DISABILITY",
               "MILITARY", "RENTAL", "RETIREMENT_PENSION", "SALARY", "TAX_REFUND", "UNEMPLOYMENT", "OTHER"],
    "LOAN_DISBURSEMENTS": ["AUTO", "CASH_ADVANCES", "EWA", "MORTGAGE", "PERSONAL", "STUDENT", "OTHER_DISBURSEMENT"],
    "LOAN_PAYMENTS": ["BNPL", "CAR_PAYMENT", "CASH_ADVANCES", "CREDIT_CARD_PAYMENT", "EWA", "MORTGAGE_PAYMENT",
                      "PERSONAL_LOAN_PAYMENT", "STUDENT_LOAN_PAYMENT", "OTHER_PAYMENT"],
    "TRANSFER_IN": ["ACCOUNT_TRANSFER", "DEPOSIT", "INVESTMENT_AND_RETIREMENT_FUNDS", "SAVINGS",
                    "TRANSFER_IN_FROM_APPS", "WIRE", "OTHER_TRANSFER_IN"],
    "TRANSFER_OUT": ["ACCOUNT_TRANSFER", "CRYPTO", "INVESTMENT_AND_RETIREMENT_FUNDS", "SAVINGS",
                     "TRANSFER_OUT_FROM_APPS", "WIRE", "WITHDRAWAL", "OTHER_TRANSFER_OUT"],
    "BANK_FEES": ["ATM_FEES", "INSUFFICIENT_FUNDS", "INTEREST_CHARGE", "FOREIGN_TRANSACTION_FEES", "OVERDRAFT_FEES",
                  "LATE_FEES", "CASH_ADVANCE", "OTHER_BANK_FEES"],
    "ENTERTAINMENT": ["CASINOS_AND_GAMBLING", "MUSIC_AND_AUDIO", "SPORTING_EVENTS_AMUSEMENT_PARKS_AND_MUSEUMS",
                      "TV_AND_MOVIES", "VIDEO_GAMES", "OTHER_ENTERTAINMENT"],
    "FOOD_AND_DRINK": ["BEER_WINE_AND_LIQUOR", "COFFEE", "FAST_FOOD", "GROCERIES", "RESTAURANT", "VENDING_MACHINES",
                       "OTHER_FOOD_AND_DRINK"],
    "GENERAL_MERCHANDISE": ["BOOKSTORES_AND_NEWSSTANDS", "CLOTHING_AND_ACCESSORIES", "CONVENIENCE_STORES",
                            "DEPARTMENT_STORES", "DISCOUNT_STORES", "ELECTRONICS", "GIFTS_AND_NOVELTIES",
                            "OFFICE_SUPPLIES", "ONLINE_MARKETPLACES", "PET_SUPPLIES", "SPORTING_GOODS", "SUPERSTORES",
                            "TOBACCO_AND_VAPE", "OTHER_GENERAL_MERCHANDISE"],
    "HOME_IMPROVEMENT": ["FURNITURE", "HARDWARE", "REPAIR_AND_MAINTENANCE", "SECURITY", "OTHER_HOME_IMPROVEMENT"],
    "MEDICAL": ["DENTAL_CARE", "EYE_CARE", "NURSING_CARE", "PHARMACIES_AND_SUPPLEMENTS", "PRIMARY_CARE",
                "VETERINARY_SERVICES", "OTHER_MEDICAL"],
    "PERSONAL_CARE": ["GYMS_AND_FITNESS_CENTERS", "HAIR_AND_BEAUTY", "LAUNDRY_AND_DRY_CLEANING",
                      "OTHER_PERSONAL_CARE"],
    "GENERAL_SERVICES": ["ACCOUNTING_AND_FINANCIAL_PLANNING", "AUTOMOTIVE", "CHILDCARE", "CONSULTING_AND_LEGAL",
                         "EDUCATION", "INSURANCE", "POSTAGE_AND_SHIPPING", "STORAGE", "OTHER_GENERAL_SERVICES"],
    "GOVERNMENT_AND_NON_PROFIT": ["DONATIONS", "GOVERNMENT_DEPARTMENTS_AND_AGENCIES", "TAX_PAYMENT",
                                  "OTHER_GOVERNMENT_AND_NON_PROFIT"],
    "TRANSPORTATION": ["BIKES_AND_SCOOTERS", "GAS", "PARKING", "PUBLIC_TRANSIT", "TAXIS_AND_RIDE_SHARES", "TOLLS",
                       "OTHER_TRANSPORTATION"],
    "TRAVEL": ["FLIGHTS", "LODGING", "RENTAL_CARS", "OTHER_TRAVEL"],
    "RENT_AND_UTILITIES": ["GAS_AND_ELECTRICITY", "INTERNET_AND_CABLE", "RENT", "SEWAGE_AND_WASTE_MANAGEMENT",
                           "TELEPHONE", "WATER", "OTHER_UTILITIES"],
    "OTHER": ["OTHER"],
}
PLAID_V2_CODES = [(primary, f"{primary}_{name}") for primary, names in PLAID_V2.items() for name in names]
# The three detailed categories that exist only in v1.
PLAID_V1_ONLY_CODES = [("INCOME", "INCOME_WAGES"), ("INCOME", "INCOME_OTHER_INCOME"),
                       ("TRANSFER_IN", "TRANSFER_IN_CASH_ADVANCES_AND_LOANS")]


def plaid_transaction(transaction_id: str, amount: float, detailed: str, date: str, **fields) -> dict:
    """A made-up transaction in the shape Plaid returns. The primary category is read off the detailed one."""
    primary = max((p for p in PLAID_V2 if detailed.startswith(p + "_")), key=len)
    return {
        "transaction_id": transaction_id,
        "account_id": "account A",
        "amount": amount,
        "date": date,
        "authorized_date": None,
        "name": "CORNER SHOP #12",
        "merchant_name": "Corner Shop",
        "payment_channel": "in store",
        "personal_finance_category": {"primary": primary, "detailed": detailed, "confidence_level": "HIGH"},
    } | fields


def test_every_plaid_category_is_either_mapped_to_a_dataset_category_or_skipped():
    assert len(PLAID_V2) == 18 and len(PLAID_V2_CODES) == 127
    mapped = skipped = 0
    for primary, detailed in PLAID_V2_CODES + PLAID_V1_ONLY_CODES:
        for channel in ("online", "in store", "other", None):
            category, reason = map_category(primary, detailed, channel)
            assert (category in CATEGORIES) != bool(reason)
            assert reason != UNRECOGNISED_CATEGORY
        mapped += category is not None
        skipped += category is None
    assert (mapped, skipped) == (74, 56)  # 53 of v2's 127 are skipped, and all 3 that only v1 has


def test_every_dataset_category_can_be_reached():
    reached = {map_category(primary, detailed, channel)[0]
               for primary, detailed in PLAID_V2_CODES for channel in ("online", "in store")}
    assert reached - {None} == set(CATEGORIES)


@pytest.mark.parametrize(
    ("detailed", "channel", "expected"),
    [
        ("FOOD_AND_DRINK_GROCERIES", "online", "grocery_net"),
        ("FOOD_AND_DRINK_GROCERIES", "in store", "grocery_pos"),
        ("FOOD_AND_DRINK_GROCERIES", "other", "grocery_pos"),
        ("FOOD_AND_DRINK_RESTAURANT", "online", "food_dining"),
        ("GENERAL_MERCHANDISE_ELECTRONICS", "online", "shopping_net"),
        ("GENERAL_MERCHANDISE_ELECTRONICS", None, "shopping_pos"),
        ("GENERAL_MERCHANDISE_ONLINE_MARKETPLACES", "other", "shopping_net"),
        ("GENERAL_MERCHANDISE_ONLINE_MARKETPLACES", None, "shopping_net"),
        ("GENERAL_MERCHANDISE_ONLINE_MARKETPLACES", "in store", "shopping_pos"),
        ("GENERAL_MERCHANDISE_PET_SUPPLIES", "online", "kids_pets"),
        ("GENERAL_MERCHANDISE_CONVENIENCE_STORES", "in store", "grocery_pos"),
        ("GENERAL_MERCHANDISE_TOBACCO_AND_VAPE", "in store", "misc_pos"),
        ("MEDICAL_VETERINARY_SERVICES", "in store", "kids_pets"),
        ("MEDICAL_DENTAL_CARE", "in store", "health_fitness"),
        ("PERSONAL_CARE_GYMS_AND_FITNESS_CENTERS", "in store", "health_fitness"),
        ("PERSONAL_CARE_HAIR_AND_BEAUTY", "in store", "personal_care"),
        ("GENERAL_SERVICES_AUTOMOTIVE", "in store", "gas_transport"),
        ("GENERAL_SERVICES_CHILDCARE", "other", "kids_pets"),
        ("GENERAL_SERVICES_INSURANCE", "online", "misc_net"),
        ("GOVERNMENT_AND_NON_PROFIT_DONATIONS", "other", "misc_pos"),
        ("TRANSPORTATION_GAS", "in store", "gas_transport"),
        ("TRAVEL_FLIGHTS", "online", "travel"),
        ("RENT_AND_UTILITIES_WATER", "online", "home"),
        ("HOME_IMPROVEMENT_HARDWARE", "in store", "home"),
        ("ENTERTAINMENT_VIDEO_GAMES", "online", "entertainment"),
        ("OTHER_OTHER", "online", "misc_net"),
    ],
)
def test_categories_map_as_agreed(detailed, channel, expected):
    primary = plaid_transaction("t", 1.0, detailed, "2026-01-01")["personal_finance_category"]["primary"]
    assert map_category(primary, detailed, channel) == (expected, "")


@pytest.mark.parametrize(
    ("primary", "detailed", "reason"),
    [
        ("RENT_AND_UTILITIES", "RENT_AND_UTILITIES_RENT", RENT),
        ("TRANSFER_OUT", "TRANSFER_OUT_WITHDRAWAL", NOT_A_CARD_PURCHASE),
        ("TRANSFER_OUT", "TRANSFER_OUT_CRYPTO", NOT_A_CARD_PURCHASE),
        ("LOAN_PAYMENTS", "LOAN_PAYMENTS_BNPL", NOT_A_CARD_PURCHASE),
        ("LOAN_PAYMENTS", "LOAN_PAYMENTS_CREDIT_CARD_PAYMENT", NOT_A_CARD_PURCHASE),
        ("TRANSFER_IN", "TRANSFER_IN_DEPOSIT", NOT_A_CARD_PURCHASE),
        ("INCOME", "INCOME_SALARY", NOT_A_CARD_PURCHASE),
        ("BANK_FEES", "BANK_FEES_OVERDRAFT_FEES", NOT_A_CARD_PURCHASE),
        ("LOAN_DISBURSEMENTS", "LOAN_DISBURSEMENTS_PERSONAL", NOT_A_CARD_PURCHASE),
        ("A_NEW_PRIMARY", "A_NEW_PRIMARY_SOMETHING", UNRECOGNISED_CATEGORY),
    ],
)
def test_skipped_categories(primary, detailed, reason):
    assert map_category(primary, detailed, "in store") == (None, reason)


def test_a_new_detailed_category_follows_its_primary_and_no_category_goes_to_misc():
    assert map_category("TRAVEL", "TRAVEL_CRUISES", "online") == ("travel", "")
    assert map_category("TRANSFER_OUT", "TRANSFER_OUT_SOMETHING_NEW", "online") == (None, NOT_A_CARD_PURCHASE)
    assert map_category(None, None, "online") == ("misc_net", "")
    assert map_category(None, None, None) == ("misc_pos", "")


def test_the_timeline_has_the_fields_the_features_read():
    adapted = adapt_transactions([
        plaid_transaction("t2", 80.0, "FOOD_AND_DRINK_GROCERIES", "2026-03-09", authorized_date="2026-03-07"),
        plaid_transaction("t1", 12.5, "TRAVEL_FLIGHTS", "2026-03-06", merchant_name=None, account_id="account B",
                          payment_channel="online"),
    ])
    timeline = adapted.timeline
    assert adapted.skipped.empty
    assert timeline["transaction_id"].tolist() == ["t1", "t2"]  # sorted by date
    # Authorised date when Plaid has one, posted date otherwise.
    assert timeline["trans_date_trans_time"].tolist() == [pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-07")]
    # Merchant name when Plaid has one, the raw description otherwise.
    assert timeline["merchant"].tolist() == ["CORNER SHOP #12", "Corner Shop"]
    # The habit rule's merchant name is never the raw description.
    assert timeline["merchant_name"].isna().tolist() == [True, False]
    assert timeline["merchant_name"].iloc[1] == "Corner Shop"
    assert timeline["cc_num"].tolist() == ["account B", "account A"]
    assert timeline["category"].tolist() == ["travel", "grocery_pos"]
    assert timeline["amt"].tolist() == [12.5, 80.0]
    assert timeline["confidence_level"].tolist() == ["HIGH", "HIGH"]


def test_the_models_payment_channel_comes_from_the_mapped_category_not_from_plaid():
    adapted = adapt_transactions([
        plaid_transaction("t1", 30.0, "FOOD_AND_DRINK_RESTAURANT", "2026-03-06", payment_channel="online"),
        plaid_transaction("t2", 30.0, "GENERAL_MERCHANDISE_ELECTRONICS", "2026-03-06", payment_channel="online"),
        plaid_transaction("t3", 30.0, "GENERAL_MERCHANDISE_ELECTRONICS", "2026-03-06", payment_channel="other"),
    ])
    features = build_base_features(adapted.timeline)[DATE_ONLY_FEATURES]
    assert features["payment_channel"].tolist() == ["unspecified", "online", "in store"]
    assert features["category"].notna().all()


def test_refunds_and_zero_amounts_are_skipped():
    adapted = adapt_transactions([
        plaid_transaction("charge", 40.0, "GENERAL_MERCHANDISE_ELECTRONICS", "2026-03-06"),
        plaid_transaction("refund", -40.0, "GENERAL_MERCHANDISE_ELECTRONICS", "2026-03-08"),
        plaid_transaction("zero", 0.0, "GENERAL_MERCHANDISE_ELECTRONICS", "2026-03-08"),
    ])
    assert adapted.timeline["transaction_id"].tolist() == ["charge"]
    assert adapted.skipped[["transaction_id", "reason"]].values.tolist() == [
        ["refund", NOT_A_CHARGE], ["zero", NOT_A_CHARGE],
    ]


def test_skipped_transactions_stay_out_of_the_history():
    purchases = [
        plaid_transaction("p1", 20.0, "FOOD_AND_DRINK_GROCERIES", "2026-03-01"),
        plaid_transaction("p2", 30.0, "FOOD_AND_DRINK_COFFEE", "2026-03-03"),
        plaid_transaction("p3", 25.0, "FOOD_AND_DRINK_GROCERIES", "2026-03-10"),
    ]
    not_purchases = [
        plaid_transaction("rent", 1800.0, "RENT_AND_UTILITIES_RENT", "2026-03-02"),
        plaid_transaction("card payment", 950.0, "LOAN_PAYMENTS_CREDIT_CARD_PAYMENT", "2026-03-04"),
        plaid_transaction("cash", 300.0, "TRANSFER_OUT_WITHDRAWAL", "2026-03-05"),
        plaid_transaction("crypto", 500.0, "TRANSFER_OUT_CRYPTO", "2026-03-06"),
        plaid_transaction("instalment", 45.0, "LOAN_PAYMENTS_BNPL", "2026-03-07"),
        plaid_transaction("refund", -30.0, "FOOD_AND_DRINK_COFFEE", "2026-03-08"),
        plaid_transaction("salary", -4000.0, "INCOME_SALARY", "2026-03-09"),
    ]
    alone = adapt_transactions(purchases)
    mixed = adapt_transactions(purchases[:1] + not_purchases + purchases[1:])

    assert sorted(mixed.skipped["transaction_id"]) == sorted(t["transaction_id"] for t in not_purchases)
    assert mixed.skipped.set_index("transaction_id")["plaid_category"]["cash"] == "TRANSFER_OUT_WITHDRAWAL"
    pd.testing.assert_frame_equal(mixed.timeline, alone.timeline)

    history = build_personal_features(mixed.timeline, to_the_day=True)
    pd.testing.assert_frame_equal(history, build_personal_features(alone.timeline, to_the_day=True))
    assert history["history_count"].tolist() == [0, 1, 2]
    assert history["spend_7d"].tolist() == [0.0, 20.0, 30.0]  # p3's week holds the coffee and none of the rest


def test_a_pending_transaction_is_dropped_when_its_posted_transaction_is_present():
    pending = plaid_transaction("pending", 61.0, "FOOD_AND_DRINK_RESTAURANT", "2026-03-04", pending=True)
    posted = plaid_transaction("posted", 73.2, "FOOD_AND_DRINK_RESTAURANT", "2026-03-05",  # tip added
                               authorized_date="2026-03-04", pending=False, pending_transaction_id="pending")
    still_pending = plaid_transaction("still pending", 9.0, "FOOD_AND_DRINK_COFFEE", "2026-03-06", pending=True)
    later = plaid_transaction("later", 15.0, "FOOD_AND_DRINK_COFFEE", "2026-03-09", pending_transaction_id=None)

    for order in ([pending, posted, still_pending, later], [later, still_pending, posted, pending]):
        adapted = adapt_transactions(order)
        assert adapted.timeline["transaction_id"].tolist() == ["posted", "still pending", "later"]
        assert adapted.skipped[["transaction_id", "reason"]].values.tolist() == [["pending", REPLACED_BY_POSTED]]
        history = build_personal_features(adapted.timeline, to_the_day=True)
        assert history["history_count"].tolist() == [0, 1, 2]  # the dinner counts once
        assert history["spend_7d"].tolist() == [0.0, 73.2, 82.2]

    # On its own, the pending transaction is a purchase like any other.
    assert adapt_transactions([pending]).timeline["transaction_id"].tolist() == ["pending"]


def test_no_transactions_gives_an_empty_timeline():
    adapted = adapt_transactions([])
    assert adapted.timeline.empty and adapted.skipped.empty
    assert build_personal_features(adapted.timeline, to_the_day=True).empty
