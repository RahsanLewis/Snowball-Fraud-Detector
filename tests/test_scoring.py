"""Tests for saving a model and scoring Plaid transactions, on a small made-up timeline and made-up transactions."""

import pandas as pd
import pytest

from fraud_detector.scoring import (
    DATE_ONLY_MODEL_CLOCK,
    DATE_ONLY_MODEL_FEATURES,
    SavedModel,
    load_model,
    save_model,
    score_plaid_transactions,
    score_timeline,
)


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
    assert list(result.columns) == ["transaction_id", "score", "alert"]
    assert result["transaction_id"].tolist() == ["usual 1", "usual 2", "large", "usual 3"]
    assert result["score"].between(0, 1).all()
    assert result["alert"].tolist() == (result["score"] >= saved.threshold).tolist()
    assert result["alert"].tolist() == [False, False, True, False]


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
        assert list(result.columns) == ["transaction_id", "score", "alert"]
        assert result.empty


def test_a_model_that_needs_a_time_of_day_cannot_score_plaid_transactions(saved):
    to_the_second = SavedModel(saved.model, saved.features, "to the second", saved.threshold, saved.results)
    with pytest.raises(ValueError, match="date only"):
        score_plaid_transactions([plaid_purchase("p1", 35.0, "2026-03-01")], to_the_second)
