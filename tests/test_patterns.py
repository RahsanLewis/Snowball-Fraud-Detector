"""Tests for the unrealistic patterns, the training options that remove them, and the two saved models."""

import numpy as np
import pandas as pd
import pytest

from fraud_detector.features import (
    AMOUNT_FEATURES, DATE_ONLY_FEATURES, PERSONAL_FEATURES, build_base_features, build_personal_features,
)
from fraud_detector.patterns import (
    RULES, alerts_with_rules, as_adapted, as_first_purchase, compare_models, has_unrealistic_pattern, large_purchases,
    with_amount,
)
from fraud_detector.scoring import (
    DATE_ONLY_MODEL_DIR, DATE_ONLY_MODEL_FEATURES, PREVIOUS_MODEL_DIR, load_model, score_plaid_transactions,
    score_timeline,
)
from fraud_detector.training import make_dataset, train_model
from test_scoring import GAS, plaid_purchase

AMOUNTS = [1, 5, 9, 15, 20, 25, 40, 75, 150, 240, 300, 400, 439, 700, 1000, 1400, 3000, 10_000]


@pytest.fixture(scope="module")
def inputs(labelled_timeline) -> pd.DataFrame:
    return pd.concat([build_base_features(labelled_timeline),
                      build_personal_features(labelled_timeline, to_the_day=True)], axis=1)


def test_the_two_patterns_are_gas_fraud_and_cards_that_only_commit_fraud():
    rows = pd.DataFrame({
        "cc_num": [1, 1, 1, 2, 2], "category": ["gas_transport", "gas_transport", "travel", "travel", "home"],
        "is_fraud": [1, 0, 1, 1, 1]})
    assert has_unrealistic_pattern(rows).tolist() == [True, False, False, True, True]


def test_changing_the_amount_matches_building_the_features_from_scratch(labelled_timeline):
    card = labelled_timeline[labelled_timeline["cc_num"] == 1].reset_index(drop=True)
    last = card.index[-1:]

    def features(timeline):
        both = [build_base_features(timeline), build_personal_features(timeline, to_the_day=True)]
        return pd.concat(both, axis=1).loc[last]

    expected = features(card.assign(amt=card["amt"].where(card.index != last[0], 439.0)))
    pd.testing.assert_frame_equal(with_amount(features(card), 439.0), expected, check_dtype=False)
    assert not np.allclose(features(card)[AMOUNT_FEATURES], expected[AMOUNT_FEATURES])


def test_a_first_purchase_has_no_history(labelled_timeline):
    first = as_first_purchase(labelled_timeline.head(50))
    assert (first["history_count"] == 0).all() and first["amount_vs_usual"].isna().all()


def test_a_higher_amount_never_lowers_the_score_of_the_model_in_use(inputs):
    model = load_model()
    scores = np.array([model.model.predict_proba(with_amount(inputs, amount)[model.features])[:, 1]
                       for amount in AMOUNTS])
    assert (np.diff(scores, axis=0) >= -1e-6).all()
    assert scores[-1].mean() > scores[0].mean()


def test_the_previous_model_breaks_that_rule_so_the_test_above_can_fail(inputs):
    model = load_model(PREVIOUS_MODEL_DIR)
    scores = np.array([model.model.predict_proba(with_amount(inputs, amount)[model.features])[:, 1]
                       for amount in AMOUNTS])
    assert (np.diff(scores, axis=0) < -0.1).any()


def test_training_can_leave_rows_out_and_never_score_a_higher_amount_lower(labelled_timeline, inputs):
    timeline = labelled_timeline.assign(  # fraud only at middling amounts, so an ordinary model learns a band
        is_fraud=labelled_timeline["amt"].between(100, 200).astype(int))
    dataset = make_dataset(timeline, 2400, inputs[[*DATE_ONLY_FEATURES, "hour"]], {"to the day": inputs[PERSONAL_FEATURES]})
    spec = (dataset, DATE_ONLY_MODEL_FEATURES, "to the day")
    rows = inputs[DATE_ONLY_MODEL_FEATURES]

    def score(model, amount):
        return model.predict_proba(with_amount(rows, amount))[:, 1]

    ordinary, rising = train_model(*spec), train_model(*spec, higher_amount_never_safer=True)
    assert (score(ordinary, 300) < score(ordinary, 150)).any()
    assert (score(rising, 300) >= score(rising, 150) - 1e-6).all()

    fraud_free = (dataset.y["train"] == 0).to_numpy()
    assert train_model(*spec, use_train=fraud_free).predict_proba(rows)[:, 1].max() < 0.01


def test_both_saved_models_load_and_differ_only_as_intended():
    new, old = load_model(DATE_ONLY_MODEL_DIR), load_model(PREVIOUS_MODEL_DIR)
    assert new.features == old.features == DATE_ONLY_MODEL_FEATURES and new.clock == old.clock
    assert load_model().threshold == new.threshold == pytest.approx(0.4796, abs=1e-4)
    assert old.threshold == pytest.approx(0.3630, abs=1e-4)


# Six months of ordinary fuel, groceries and one $300 purchase.
HISTORY = [plaid_purchase(f"fuel {n}", 38.0 + n, f"2026-0{n}-05", merchant_name="Usual Gas", **GAS) for n in range(1, 7)]
HISTORY += [plaid_purchase(f"food {n}", 60.0 + n, f"2026-0{n}-12") for n in range(1, 7)]
HISTORY.append(plaid_purchase("sofa", 300.0, "2026-03-20", merchant_name="Sofa Store"))


@pytest.mark.parametrize(("amount", "channel", "alert", "by_rule"), [
    (9.0, "in store", False, False), (9.0, "online", False, False), (439.0, "online", True, True)])
def test_gas_at_a_merchant_new_to_the_user_with_the_model_in_use(amount, channel, alert, by_rule):
    this = plaid_purchase("this", amount, "2026-06-20", merchant_name="New Gas", payment_channel=channel, **GAS)
    result = score_plaid_transactions([*HISTORY, this], load_model()).set_index("transaction_id").loc["this"]
    assert (result["alert"], result["large_purchase_rule_applied"]) == (alert, by_rule)


def test_alerts_for_the_whole_dataset_match_scoring_one_user_at_a_time(labelled_timeline, saved):
    adapted = as_adapted(labelled_timeline)
    large = large_purchases(adapted)
    alert = alerts_with_rules(adapted, saved, large)
    plaid = {"entertainment": "ENTERTAINMENT_VIDEO_GAMES", "food_dining": "FOOD_AND_DRINK_RESTAURANT",
             "gas_transport": "TRANSPORTATION_GAS", "grocery": "FOOD_AND_DRINK_GROCERIES",
             "health_fitness": "MEDICAL_DENTAL_CARE", "home": "HOME_IMPROVEMENT_FURNITURE",
             "kids_pets": "GENERAL_MERCHANDISE_PET_SUPPLIES", "misc": "GENERAL_SERVICES_STORAGE",
             "personal_care": "PERSONAL_CARE_HAIR_AND_BEAUTY", "shopping": "GENERAL_MERCHANDISE_ELECTRONICS",
             "travel": "TRAVEL_FLIGHTS"}
    primaries = ("ENTERTAINMENT", "FOOD_AND_DRINK", "TRANSPORTATION", "MEDICAL", "HOME_IMPROVEMENT",
                 "GENERAL_MERCHANDISE", "GENERAL_SERVICES", "PERSONAL_CARE", "TRAVEL")
    for card in (1, 2, 3):
        rows = adapted[adapted["cc_num"] == card]
        transactions = [{
            "transaction_id": str(row.Index), "account_id": "a", "amount": row.amt, "merchant_name": row.merchant,
            "date": str(row.trans_date_trans_time.date()), "payment_channel": row.channel,
            "personal_finance_category": {
                "primary": next(p for p in primaries if plaid[row.limit_category].startswith(p)),
                "detailed": plaid[row.limit_category]}} for row in rows.itertuples()]
        assert score_plaid_transactions(transactions, saved)["alert"].tolist() == alert[rows.index].tolist()
    assert (alerts_with_rules(adapted, saved, large, without=RULES).sum()
            == (score_timeline(adapted, saved)["score"] >= saved.threshold).sum())


def test_results_are_given_with_and_without_the_two_patterns():
    rows = pd.DataFrame({"cc_num": [1, 1, 1, 2], "category": ["gas_transport", "home", "home", "home"],
                         "is_fraud": [1, 1, 0, 1]})
    table = compare_models(rows, {"m": np.array([True, True, True, False])}, pd.Series([False, False, False, True]))
    assert table.loc[("original", "m"), "frauds"] == 3 and table.loc[("original", "m"), "frauds caught"] == 2
    filtered = table.loc[("without the two patterns", "m")]
    assert (filtered["frauds"], filtered["recall %"], filtered["false alerts per user"]) == (1, 100.0, 1.0)
