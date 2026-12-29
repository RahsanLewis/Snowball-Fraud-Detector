"""Tests for saving a model and scoring Plaid transactions, on a small made-up timeline and made-up transactions."""

from dataclasses import replace

import pandas as pd
import pytest

from fraud_detector.features import CATEGORIES, DATE_ONLY_FEATURES, build_base_features
from fraud_detector.plaid import limit_category
from fraud_detector.reasons import LIMIT_CATEGORY_NAMES
from fraud_detector.scoring import (
    DATE_ONLY_MODEL_CLOCK,
    DATE_ONLY_MODEL_FEATURES,
    PURCHASE_LIMITS,
    SavedModel,
    load_model,
    save_model,
    score_plaid_transactions,
    score_timeline,
)
from fraud_detector.training import make_dataset, train_model

PLAID_SCORE_COLUMNS = ["transaction_id", "score", "alert", "not_enough_history", "habit_rule_applied",
                      "large_purchase_rule_applied"]


def plaid_purchase(transaction_id: str, amount: float, date: str, **fields) -> dict:
    return {
        "transaction_id": transaction_id,
        "account_id": "account A",
        "amount": amount,
        "date": date,
        "merchant_name": "Corner Shop",
        "payment_channel": "in store",
        "personal_finance_category": {"primary": "FOOD_AND_DRINK", "detailed": "FOOD_AND_DRINK_GROCERIES"},
    } | fields


def test_a_saved_model_loads_back_with_the_same_scores_threshold_and_features(labelled_timeline, saved, tmp_path):
    loaded = load_model(save_model(saved, tmp_path / "model"))
    assert loaded.features == saved.features == DATE_ONLY_MODEL_FEATURES
    assert loaded.clock == saved.clock
    assert loaded.threshold == saved.threshold
    assert loaded.results == saved.results
    before, after = score_timeline(labelled_timeline, saved), score_timeline(labelled_timeline, loaded)
    pd.testing.assert_frame_equal(before, after)
    assert before["alert"].any() and not before["alert"].all()


def test_loading_a_model_that_was_never_saved_says_how_to_make_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_model.py"):
        load_model(tmp_path / "nothing here")


def test_each_plaid_purchase_gets_a_score_and_an_alert(saved):
    transactions = [
        plaid_purchase("usual 1", 35.0, "2026-03-01"),
        plaid_purchase("usual 2", 42.0, "2026-03-04"),
        plaid_purchase("large", 950.0, "2026-03-09"),
        plaid_purchase("usual 3", 38.0, "2026-03-12"),
    ]
    result = score_plaid_transactions(transactions, saved)
    assert list(result.columns) == PLAID_SCORE_COLUMNS
    assert result["transaction_id"].tolist() == ["usual 1", "usual 2", "large", "usual 3"]
    assert result["score"].between(0, 1).all()
    assert result["not_enough_history"].tolist() == [True, False, False, False]
    assert result["alert"].tolist() == [False, False, True, False]


def test_no_alert_on_a_cards_first_day_however_high_the_score(saved):
    first_day = [plaid_purchase("first", 950.0, "2026-03-01"), plaid_purchase("same day", 900.0, "2026-03-01")]
    result = score_plaid_transactions(first_day, saved)
    assert (result["score"] >= saved.threshold).all()  # the score is returned unchanged
    assert not result["alert"].any()
    assert result["not_enough_history"].all()


def test_one_purchase_on_an_earlier_day_is_enough_history(saved):
    transactions = [plaid_purchase("first", 35.0, "2026-03-01"), plaid_purchase("next day", 950.0, "2026-03-02")]
    result = score_plaid_transactions(transactions, saved).set_index("transaction_id")
    assert result["not_enough_history"].to_dict() == {"first": True, "next day": False}
    assert result.loc["next day", "alert"]


def test_history_on_another_account_or_in_skipped_transactions_does_not_count(saved):
    transactions = [
        plaid_purchase("other account", 35.0, "2026-03-01", account_id="account B"),
        plaid_purchase("refund", -35.0, "2026-03-02"),
        plaid_purchase("first pending", 950.0, "2026-03-04", pending=True),
        plaid_purchase("first", 950.0, "2026-03-05", pending_transaction_id="first pending"),
    ]
    first = score_plaid_transactions(transactions, saved).set_index("transaction_id").loc["first"]
    assert first["score"] >= saved.threshold
    assert first["not_enough_history"] and not first["alert"]


def test_with_enough_history_an_alert_is_still_a_score_at_or_above_the_threshold(labelled_timeline, saved):
    result = score_timeline(labelled_timeline, saved)
    first_day = labelled_timeline.groupby("cc_num")["trans_date_trans_time"].transform("min")
    assert (result["not_enough_history"] == (labelled_timeline["trans_date_trans_time"] == first_day)).all()
    enough = result[~result["not_enough_history"]]
    assert enough["alert"].any()
    assert (enough["alert"] == (enough["score"] >= saved.threshold)).all()


def test_a_model_without_history_features_alerts_on_score_alone(labelled_timeline):
    dataset = make_dataset(labelled_timeline, 2400, build_base_features(labelled_timeline))
    base_only = SavedModel(train_model(dataset, DATE_ONLY_FEATURES), DATE_ONLY_FEATURES, None, 0.0, {})
    first = [plaid_purchase("first", 950.0, "2026-03-01")]
    # The thresholds come from the purchase's own score, which differs slightly between machines.
    [score] = score_plaid_transactions(first, base_only)["score"].tolist()
    for threshold, alert in [(score, True), (score + 0.01, False)]:
        result = score_plaid_transactions(first, replace(base_only, threshold=threshold))
        assert result["alert"].tolist() == [alert]
        assert result["not_enough_history"].tolist() == [False]


def test_skipped_and_replaced_transactions_get_no_score_and_do_not_change_the_others(saved):
    purchases = [
        plaid_purchase("p1", 35.0, "2026-03-01"),
        plaid_purchase("p2", 950.0, "2026-03-05", pending_transaction_id="p2 pending"),
        plaid_purchase("p3", 40.0, "2026-03-09"),
    ]
    others = [
        plaid_purchase("p2 pending", 900.0, "2026-03-04", pending=True),
        plaid_purchase("refund", -35.0, "2026-03-02"),
        plaid_purchase("rent", 1800.0, "2026-03-03",
                       personal_finance_category={"primary": "RENT_AND_UTILITIES", "detailed": "RENT_AND_UTILITIES_RENT"}),
        plaid_purchase("cash", 300.0, "2026-03-06",
                       personal_finance_category={"primary": "TRANSFER_OUT", "detailed": "TRANSFER_OUT_WITHDRAWAL"}),
    ]
    alone = score_plaid_transactions(purchases, saved)
    mixed = score_plaid_transactions(others + purchases, saved)
    assert mixed["transaction_id"].tolist() == ["p1", "p2", "p3"]
    pd.testing.assert_frame_equal(mixed, alone)


def test_a_purchase_is_scored_against_earlier_purchases_on_the_same_account_only(saved):
    account_a = [plaid_purchase(f"a{n}", 30.0 + n, f"2026-03-{n + 1:02d}") for n in range(10)]
    account_b = [plaid_purchase("b1", 60.0, "2026-03-20", account_id="account B")]
    together = score_plaid_transactions(account_a + account_b, saved).set_index("transaction_id")
    b_alone = score_plaid_transactions(account_b, saved).set_index("transaction_id")
    assert together.loc["b1", "score"] == b_alone.loc["b1", "score"]


def test_no_purchases_gives_no_scores(saved):
    refund_only = [plaid_purchase("refund", -20.0, "2026-03-02")]
    for transactions in ([], refund_only):
        result = score_plaid_transactions(transactions, saved)
        assert list(result.columns) == PLAID_SCORE_COLUMNS
        assert result.empty


def test_a_model_that_needs_a_time_of_day_cannot_score_plaid_transactions(saved):
    to_the_second = SavedModel(saved.model, saved.features, "to the second", saved.threshold, saved.results)
    with pytest.raises(ValueError, match="date only"):
        score_plaid_transactions([plaid_purchase("p1", 35.0, "2026-03-01")], to_the_second)


# --- The habit rule ---


@pytest.fixture
def alerts_on_everything(saved) -> SavedModel:
    """With a threshold of zero every purchase on a card with history alerts, unless the habit rule stops it."""
    return replace(saved, threshold=0.0)


def lunches(*dates: str, amount: float = 10.0, **fields) -> list[dict]:
    return [plaid_purchase(f"{fields.get('account_id', 'A')} {date}", amount, date, merchant_name="Fuel Stop", **fields)
            for date in dates]


THREE_DAYS = ("2026-03-02", "2026-03-04", "2026-03-06")


def judge(earlier: list[dict], saved: SavedModel, amount: float = 10.0, **fields) -> pd.Series:
    """The result for a purchase at Fuel Stop on 2026-03-10, after ``earlier``.

    A purchase elsewhere gives its account history, so "not enough history" never decides the result.
    """
    start = plaid_purchase("start", 20.0, "2026-02-20", merchant_name="Bookshop")
    this = plaid_purchase("this", amount, "2026-03-10", **({"merchant_name": "Fuel Stop"} | fields))
    return score_plaid_transactions([start, *earlier, this], saved).set_index("transaction_id").loc["this"]


def assert_stopped(result: pd.Series) -> None:
    assert result["habit_rule_applied"] and not result["alert"]


def assert_alerts(result: pd.Series) -> None:
    assert result["alert"] and not result["habit_rule_applied"]


def test_a_habit_on_three_earlier_days_stops_the_alert_and_keeps_the_score(alerts_on_everything):
    result = judge(lunches(*THREE_DAYS), alerts_on_everything)
    assert_stopped(result)
    never = replace(alerts_on_everything, threshold=2.0)
    assert result["score"] == judge(lunches(*THREE_DAYS), never)["score"]


def test_two_earlier_days_are_not_a_habit_however_many_visits(alerts_on_everything):
    twice_a_day = lunches(*THREE_DAYS[:2]) + [
        visit | {"transaction_id": visit["transaction_id"] + " again"} for visit in lunches(*THREE_DAYS[:2])]
    assert_alerts(judge(twice_a_day, alerts_on_everything))


def test_visits_on_the_same_day_or_later_do_not_count(alerts_on_everything):
    assert_alerts(judge(lunches(*THREE_DAYS[:2], "2026-03-10", "2026-03-11"), alerts_on_everything))


@pytest.mark.parametrize(("earlier_amount", "counts"), [(4.99, False), (5.0, True), (15.0, True), (15.01, False)])
def test_only_amounts_within_half_of_this_one_count(alerts_on_everything, earlier_amount, counts):
    result = judge(lunches(*THREE_DAYS, amount=earlier_amount), alerts_on_everything)
    (assert_stopped if counts else assert_alerts)(result)


def test_larger_fuel_fill_ups_at_the_same_merchant_neither_count_nor_cancel_the_habit(alerts_on_everything):
    fill_ups = [plaid_purchase(f"fuel {date}", 55.0, date, merchant_name="Fuel Stop")
                for date in ("2026-03-01", "2026-03-03", "2026-03-04", "2026-03-07", "2026-03-09")]
    assert_alerts(judge(fill_ups, alerts_on_everything))
    assert_alerts(judge(fill_ups + lunches(*THREE_DAYS[:2]), alerts_on_everything))
    assert_stopped(judge(fill_ups + lunches(*THREE_DAYS), alerts_on_everything))


@pytest.mark.parametrize(("amount", "stopped"), [(100.0, True), (100.01, False)])
def test_a_purchase_over_100_dollars_can_always_alert(alerts_on_everything, amount, stopped):
    result = judge(lunches(*THREE_DAYS, amount=100.0), alerts_on_everything, amount=amount)
    (assert_stopped if stopped else assert_alerts)(result)


def test_visits_on_all_of_the_users_cards_count_together(alerts_on_everything):
    across = lunches(*THREE_DAYS[:1]) + lunches(*THREE_DAYS[1:], account_id="account B")
    assert_stopped(judge(across, alerts_on_everything))


@pytest.mark.parametrize("missing", [None, "", "  "])
def test_without_a_merchant_name_the_rule_never_applies(alerts_on_everything, missing):
    unnamed = [visit | {"merchant_name": missing, "name": "FUEL STOP #1"} for visit in lunches(*THREE_DAYS)]
    assert_alerts(judge(unnamed, alerts_on_everything, merchant_name=missing, name="FUEL STOP #1"))
    # A raw description equal to a merchant's name is not that merchant's name.
    raw = [visit | {"merchant_name": missing, "name": "Fuel Stop"} for visit in lunches(*THREE_DAYS)]
    assert_alerts(judge(raw, alerts_on_everything))


def test_visits_to_other_merchants_and_skipped_transactions_do_not_count(alerts_on_everything):
    elsewhere = [visit | {"merchant_name": "Other Fuel"} for visit in lunches(*THREE_DAYS)]
    assert_alerts(judge(elsewhere, alerts_on_everything))
    fees = lunches(*THREE_DAYS, personal_finance_category={"primary": "BANK_FEES", "detailed": "BANK_FEES_ATM_FEES"})
    assert_alerts(judge(fees, alerts_on_everything))


def test_a_new_card_says_not_enough_history_rather_than_habit(alerts_on_everything):
    result = judge(lunches(*THREE_DAYS), alerts_on_everything, account_id="new card")
    assert result["not_enough_history"]
    assert not result["alert"] and not result["habit_rule_applied"]


def test_the_field_is_false_when_the_score_would_not_have_alerted(saved):
    result = judge(lunches(*THREE_DAYS), replace(saved, threshold=2.0))
    assert not result["alert"] and not result["habit_rule_applied"]


# --- The large purchase rule ---


@pytest.fixture
def never_alerts(saved) -> SavedModel:
    """With a threshold no score can reach, only the large purchase rule can raise an alert."""
    return replace(saved, threshold=2.0)


# The user's largest earlier purchase is $300, and their first was on 2026-01-01.
EARLIER = [
    plaid_purchase("first", 40.0, "2026-01-01"),
    plaid_purchase("largest", 300.0, "2026-02-01", merchant_name="Sofa Store"),
    plaid_purchase("usual", 45.0, "2026-04-01"),
]


def judge_large(saved: SavedModel, amount: float = 600.0, date: str = "2026-04-10",
                earlier: list[dict] = EARLIER, **fields) -> pd.Series:
    """The result for a purchase at a merchant new to the user, after ``earlier``."""
    this = plaid_purchase("this", amount, date, **({"merchant_name": "Unknown Store"} | fields))
    return score_plaid_transactions([*earlier, this], saved).set_index("transaction_id").loc["this"]


def assert_raised(result: pd.Series) -> None:
    assert result["alert"] and result["large_purchase_rule_applied"] and not result["habit_rule_applied"]


def assert_quiet(result: pd.Series) -> None:
    assert not result["alert"] and not result["large_purchase_rule_applied"]


def test_a_far_larger_purchase_at_a_new_merchant_alerts_and_keeps_its_score(never_alerts, alerts_on_everything):
    result = judge_large(never_alerts)
    assert_raised(result)
    assert result["score"] < never_alerts.threshold
    assert result["score"] == judge_large(alerts_on_everything)["score"]


def test_the_large_purchase_field_is_false_when_the_model_alerted_anyway(alerts_on_everything):
    result = judge_large(alerts_on_everything)
    assert result["alert"] and not result["large_purchase_rule_applied"]


@pytest.mark.parametrize(("amount", "raised"), [(599.99, False), (600.0, True)])
def test_the_amount_must_be_twice_the_largest_earlier_purchase(never_alerts, amount, raised):
    (assert_raised if raised else assert_quiet)(judge_large(never_alerts, amount))


@pytest.mark.parametrize(("date", "raised"), [("2026-03-01", False), ("2026-03-02", True)])
def test_the_rule_waits_for_60_days_of_history(never_alerts, date, raised):
    (assert_raised if raised else assert_quiet)(judge_large(never_alerts, date=date, earlier=EARLIER[:2]))


def test_a_merchant_the_user_paid_before_on_any_card_is_not_new(never_alerts):
    for card in ("account A", "account B"):
        visit = plaid_purchase("visit", 5.0, "2026-03-20", merchant_name="Unknown Store", account_id=card)
        assert_quiet(judge_large(never_alerts, 499.99, earlier=[EARLIER[0], visit]))
        assert_raised(judge_large(never_alerts, 500.0, earlier=[EARLIER[0], visit]))


def test_the_largest_purchase_and_the_wait_count_every_card(never_alerts):
    other_card = [purchase | {"account_id": "account B"} for purchase in EARLIER[:2]]
    assert_raised(judge_large(never_alerts, 600.0, earlier=[*other_card, EARLIER[2]]))
    assert_quiet(judge_large(never_alerts, 599.99, earlier=[*other_card, EARLIER[2]]))


def test_purchases_on_the_same_day_or_later_are_not_earlier(never_alerts):
    others = [plaid_purchase(f"other {day}", 5000.0, day, merchant_name="Unknown Store")
              for day in ("2026-04-10", "2026-04-11")]
    assert_raised(judge_large(never_alerts, earlier=[*EARLIER, *others]))


# One Plaid category for each row of the limits.
PLAID_CODES = {
    "gas_transport": ("TRANSPORTATION", "TRANSPORTATION_GAS"),
    "grocery": ("FOOD_AND_DRINK", "FOOD_AND_DRINK_GROCERIES"),
    "food_dining": ("FOOD_AND_DRINK", "FOOD_AND_DRINK_RESTAURANT"),
    "personal_care": ("PERSONAL_CARE", "PERSONAL_CARE_HAIR_AND_BEAUTY"),
    "health_fitness": ("MEDICAL", "MEDICAL_DENTAL_CARE"),
    "entertainment": ("ENTERTAINMENT", "ENTERTAINMENT_VIDEO_GAMES"),
    "kids_pets": ("GENERAL_MERCHANDISE", "GENERAL_MERCHANDISE_PET_SUPPLIES"),
    "misc": ("GENERAL_SERVICES", "GENERAL_SERVICES_STORAGE"),
    "shopping": ("GENERAL_MERCHANDISE", "GENERAL_MERCHANDISE_ELECTRONICS"),
    "home": ("HOME_IMPROVEMENT", "HOME_IMPROVEMENT_FURNITURE"),
    "travel": ("TRAVEL", "TRAVEL_FLIGHTS"),
}
# As agreed: used before, new merchant, new merchant and unusual channel, usual channel.
AGREED_LIMITS = {
    "gas_transport": (200, 150, 75, "in store"),
    "grocery": (500, 300, 200, "in store"),
    "food_dining": (400, 250, 150, "in store"),
    "personal_care": (400, 250, 150, "in store"),
    "health_fitness": (600, 400, 250, "in store"),
    "entertainment": (500, 300, None, None),
    "kids_pets": (500, 300, None, None),
    "misc": (750, 400, None, None),
    "shopping": (1000, 500, None, None),
    "home": (1500, 800, None, None),
    "travel": (2000, 1000, 800, "online"),
}


def plaid_category(code: str) -> dict:
    primary, detailed = PLAID_CODES.get(code, (None, code))
    if primary is None:
        primary = next(p for p in ("TRANSPORTATION", "GENERAL_SERVICES") if detailed.startswith(p))
    return {"personal_finance_category": {"primary": primary, "detailed": detailed}}


GAS = plaid_category("gas_transport")
START = plaid_purchase("start", 1.0, "2026-01-01", merchant_name="Usual Place", **plaid_category("home"))


def assert_limit(saved: SavedModel, limit: float, **fields) -> None:
    """The purchase alerts at ``limit`` and not a cent below, with nothing earlier in its way."""
    assert_quiet(judge_large(saved, limit - 0.01, earlier=[START], **fields))
    assert_raised(judge_large(saved, limit, earlier=[START], **fields))


def test_every_category_has_limits_and_a_name():
    categories = {limit_category(category, "TRANSPORTATION_GAS") for category in CATEGORIES}
    assert set(PURCHASE_LIMITS) == set(AGREED_LIMITS) == set(LIMIT_CATEGORY_NAMES) == categories


@pytest.mark.parametrize("category", AGREED_LIMITS)
def test_each_limit_applies_from_exactly_its_amount(never_alerts, category):
    used, new, unusual, usual = AGREED_LIMITS[category]
    fields = plaid_category(category)
    for channel in ("in store", "online"):
        odd = usual is not None and channel != usual
        assert_limit(never_alerts, used, merchant_name="Usual Place", payment_channel=channel, **fields)
        assert_limit(never_alerts, unusual if odd else new, payment_channel=channel, **fields)


def test_439_dollars_of_online_gas_at_a_new_merchant_alerts(never_alerts):
    big_elsewhere = plaid_purchase("sofa", 400.0, "2026-02-10", merchant_name="Sofa Store", **plaid_category("home"))
    fuel = plaid_purchase("fuel", 45.0, "2026-03-01", merchant_name="Usual Gas", **GAS)
    for earlier in ([START], [START, big_elsewhere], [START, big_elsewhere, fuel]):
        assert_raised(judge_large(never_alerts, 439.0, earlier=earlier, payment_channel="online", **GAS))


def test_an_unusual_channel_still_needs_twice_the_largest_in_the_category(never_alerts):
    fuel = plaid_purchase("fuel", 60.0, "2026-03-01", merchant_name="Usual Gas", **GAS)
    for amount, check in ((119.99, assert_quiet), (120.0, assert_raised)):
        check(judge_large(never_alerts, amount, earlier=[START, fuel], payment_channel="online", **GAS))


def test_otherwise_the_amount_must_be_twice_the_largest_in_any_category(never_alerts):
    """Fuel at $439 in store, or online at a merchant used before, is judged against the $400 sofa too."""
    sofa = plaid_purchase("sofa", 400.0, "2026-02-10", merchant_name="Sofa Store", **plaid_category("home"))
    for fields in ({}, {"payment_channel": "online", "merchant_name": "Usual Place"}):
        assert_quiet(judge_large(never_alerts, 799.99, earlier=[START, sofa], **GAS, **fields))
        assert_raised(judge_large(never_alerts, 800.0, earlier=[START, sofa], **GAS, **fields))


def test_online_and_in_store_purchases_share_one_largest(never_alerts):
    online = plaid_purchase("online", 150.0, "2026-02-01", merchant_name="Web Grocer", payment_channel="online")
    assert_quiet(judge_large(never_alerts, 299.99, earlier=[START, online], payment_channel="online"))
    assert_raised(judge_large(never_alerts, 300.0, earlier=[START, online], payment_channel="online"))


@pytest.mark.parametrize("unknown", [None, "other", ""])
def test_an_unknown_channel_is_not_unusual(never_alerts, unknown):
    assert_limit(never_alerts, 150, payment_channel=unknown, **GAS)
    assert_limit(never_alerts, 1000, payment_channel=unknown, **plaid_category("travel"))


@pytest.mark.parametrize("missing", [None, "", "  "])
def test_a_merchant_without_a_name_is_not_new(never_alerts, missing):
    for channel in ("in store", "online"):
        assert_limit(never_alerts, 200, merchant_name=missing, name="UNKNOWN #1", payment_channel=channel, **GAS)


@pytest.mark.parametrize("detailed", [
    "GENERAL_SERVICES_AUTOMOTIVE", "TRANSPORTATION_PARKING", "TRANSPORTATION_TOLLS", "TRANSPORTATION_PUBLIC_TRANSIT",
    "TRANSPORTATION_TAXIS_AND_RIDE_SHARES", "TRANSPORTATION_BIKES_AND_SCOOTERS", "TRANSPORTATION_OTHER_TRANSPORTATION"])
def test_only_fuel_gets_the_gas_limits(never_alerts, detailed):
    for channel in ("in store", "online"):
        assert_limit(never_alerts, 400, payment_channel=channel, **plaid_category(detailed))
    # Nor does it count as an earlier fuel purchase.
    repair = plaid_purchase("repair", 100.0, "2026-02-10", merchant_name="Garage", **plaid_category(detailed))
    assert_raised(judge_large(never_alerts, 75.0, earlier=[START, repair], payment_channel="online", **GAS))


def test_a_new_card_gets_no_large_purchase_alert(never_alerts):
    result = judge_large(never_alerts, 5000.0, account_id="new card")
    assert result["not_enough_history"]
    assert_quiet(result)


def test_skipped_transactions_do_not_raise_the_largest_purchase(never_alerts):
    rent = plaid_purchase("rent", 2000.0, "2026-03-01", personal_finance_category={
        "primary": "RENT_AND_UTILITIES", "detailed": "RENT_AND_UTILITIES_RENT"})
    assert_raised(judge_large(never_alerts, earlier=[*EARLIER, rent]))
