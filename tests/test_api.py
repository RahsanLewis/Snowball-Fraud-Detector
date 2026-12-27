"""Tests for the scoring API, on a small made-up model and made-up transactions only."""

import logging
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from fraud_detector import api
from fraud_detector.api import API_KEY_HEADER, API_KEY_PLACEHOLDER, API_KEY_VARIABLE, MAX_TRANSACTIONS, create_app
from fraud_detector.plaid import NOT_A_CARD_PURCHASE, NOT_A_CHARGE, REPLACED_BY_POSTED, RENT
from fraud_detector.scoring import save_model, score_plaid_transactions

KEY = "a made-up key for tests"
WITH_KEY = {API_KEY_HEADER: KEY}


def plaid_transaction(transaction_id: str, amount: float, date: str, detailed: str = "FOOD_AND_DRINK_GROCERIES",
                      **fields) -> dict:
    primary = next(p for p in ("FOOD_AND_DRINK", "RENT_AND_UTILITIES", "TRANSFER_OUT", "GENERAL_MERCHANDISE")
                   if detailed.startswith(p))
    return {
        "transaction_id": transaction_id,
        "account_id": "account A",
        "amount": amount,
        "date": date,
        "authorized_date": None,
        "name": "ZANZIBAR TRADING #12",
        "merchant_name": "Zanzibar Trading",
        "payment_channel": "in store",
        "personal_finance_category": {"primary": primary, "detailed": detailed, "confidence_level": "HIGH"},
        "pending": False,
        "pending_transaction_id": None,
        "iso_currency_code": "USD",  # a field the API does not read
    } | fields


TRANSACTIONS = [
    plaid_transaction("usual 1", 35.0, "2026-03-01"),
    plaid_transaction("rent", 1800.0, "2026-03-02", "RENT_AND_UTILITIES_RENT"),
    plaid_transaction("refund", -35.0, "2026-03-03"),
    plaid_transaction("usual 2", 42.0, "2026-03-04"),
    plaid_transaction("cash", 300.0, "2026-03-05", "TRANSFER_OUT_WITHDRAWAL"),
    plaid_transaction("large pending", 900.0, "2026-03-08", "GENERAL_MERCHANDISE_ELECTRONICS", pending=True),
    plaid_transaction("large", 950.0, "2026-03-09", "GENERAL_MERCHANDISE_ELECTRONICS",
                      pending_transaction_id="large pending"),
    plaid_transaction("usual 3", 38.0, "2026-03-12"),
]


@pytest.fixture(scope="module")
def model_dir(saved, tmp_path_factory):
    return save_model(saved, tmp_path_factory.mktemp("model"))


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    with TestClient(create_app(model_dir)) as test_client:
        yield test_client


def test_score_returns_each_purchase_and_the_skipped_transactions_with_reasons(client, saved):
    response = client.post("/score", json={"transactions": TRANSACTIONS}, headers=WITH_KEY)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"purchases", "skipped"}

    assert [purchase["transaction_id"] for purchase in body["purchases"]] == ["usual 1", "usual 2", "large", "usual 3"]
    assert [purchase["alert"] for purchase in body["purchases"]] == [False, False, True, False]
    assert all(set(purchase) == {"transaction_id", "score", "alert", "not_enough_history", "habit_rule_applied"}
               for purchase in body["purchases"])
    assert [purchase["not_enough_history"] for purchase in body["purchases"]] == [True, False, False, False]
    assert not any(purchase["habit_rule_applied"] for purchase in body["purchases"])
    direct = score_plaid_transactions(TRANSACTIONS, saved)
    assert [purchase["score"] for purchase in body["purchases"]] == pytest.approx(direct["score"].tolist())

    assert {skip["transaction_id"]: skip["reason"] for skip in body["skipped"]} == {
        "rent": RENT, "refund": NOT_A_CHARGE, "cash": NOT_A_CARD_PURCHASE, "large pending": REPLACED_BY_POSTED,
    }


def test_a_high_score_on_a_cards_first_day_is_returned_without_an_alert(client, saved):
    first = plaid_transaction("first", 950.0, "2026-03-09", "GENERAL_MERCHANDISE_ELECTRONICS")
    response = client.post("/score", json={"transactions": [first]}, headers=WITH_KEY)
    assert response.status_code == 200
    [purchase] = response.json()["purchases"]
    assert purchase["score"] >= saved.threshold
    assert purchase["alert"] is False
    assert purchase["not_enough_history"] is True


def test_score_says_when_the_habit_rule_stopped_an_alert(saved, tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    alerts_on_everything = save_model(replace(saved, threshold=0.0), tmp_path / "model")
    visits = [plaid_transaction(f"visit {day}", 10.0, f"2026-03-{day:02d}") for day in range(1, 5)]
    with TestClient(create_app(alerts_on_everything)) as test_client:
        response = test_client.post("/score", json={"transactions": visits}, headers=WITH_KEY)
    assert response.status_code == 200
    purchases = response.json()["purchases"]
    assert [purchase["alert"] for purchase in purchases] == [False, True, True, False]
    assert [purchase["habit_rule_applied"] for purchase in purchases] == [False, False, False, True]


def test_no_transactions_gives_empty_lists(client):
    response = client.post("/score", json={"transactions": []}, headers=WITH_KEY)
    assert response.status_code == 200
    assert response.json() == {"purchases": [], "skipped": []}


def test_health_says_the_model_is_loaded_and_needs_no_key(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


@pytest.mark.parametrize("headers", [{}, {API_KEY_HEADER: "wrong"}, {API_KEY_HEADER: ""}, {"Authorization": KEY}])
def test_score_is_refused_without_the_right_key(client, headers):
    response = client.post("/score", json={"transactions": TRANSACTIONS}, headers=headers)
    assert response.status_code == 401
    assert "purchases" not in response.json()


@pytest.mark.parametrize("value", [None, "", "   ", API_KEY_PLACEHOLDER])
def test_the_app_refuses_to_start_without_a_key(model_dir, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(API_KEY_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(API_KEY_VARIABLE, value)
    with pytest.raises(RuntimeError, match=f"{API_KEY_VARIABLE} is not set"):
        create_app(model_dir)


def test_the_app_refuses_to_start_without_a_saved_model(tmp_path, monkeypatch):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    with pytest.raises(FileNotFoundError, match="Run scripts/train_model.py first"):
        with TestClient(create_app(tmp_path / "no model here")):
            pass


def test_the_model_is_loaded_once_at_startup(model_dir, monkeypatch):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    loads = []
    real_load = api.load_model
    monkeypatch.setattr(api, "load_model", lambda directory: loads.append(directory) or real_load(directory))
    with TestClient(create_app(model_dir)) as test_client:
        for _ in range(3):
            assert test_client.post("/score", json={"transactions": TRANSACTIONS}, headers=WITH_KEY).status_code == 200
    assert loads == [model_dir]


def changed(**fields) -> dict:
    return {"transactions": [TRANSACTIONS[0] | fields]}


def without(field: str) -> dict:
    return {"transactions": [{name: value for name, value in TRANSACTIONS[0].items() if name != field}]}


@pytest.mark.parametrize(
    ("body", "where"),
    [
        ({}, "body.transactions"),
        ({"transactions": "ZANZIBAR"}, "body.transactions"),
        ({"transactions": ["ZANZIBAR"]}, "body.transactions.0"),
        (without("transaction_id"), "body.transactions.0.transaction_id"),
        (without("account_id"), "body.transactions.0.account_id"),
        (without("amount"), "body.transactions.0.amount"),
        (without("date"), "body.transactions.0.date"),
        (changed(transaction_id=""), "body.transactions.0.transaction_id"),
        (changed(amount="ZANZIBAR dollars"), "body.transactions.0.amount"),
        (changed(amount=None), "body.transactions.0.amount"),
        (changed(date="ZANZIBAR 2026"), "body.transactions.0.date"),
        (changed(date="2026-02-30"), "body.transactions.0.date"),
        (changed(authorized_date="03/01/2026"), "body.transactions.0.authorized_date"),
        (changed(personal_finance_category="ZANZIBAR"), "body.transactions.0.personal_finance_category"),
        (changed(pending="ZANZIBAR"), "body.transactions.0.pending"),
        ({"transactions": [TRANSACTIONS[0], TRANSACTIONS[0]]}, "body"),
        ({"transactions": [plaid_transaction(f"t{n}", 1.0, "2026-03-01") for n in range(MAX_TRANSACTIONS + 1)]},
         "body.transactions"),
    ],
)
def test_a_badly_formed_request_is_rejected_with_where_and_why_and_without_what_was_sent(client, body, where):
    response = client.post("/score", json=body, headers=WITH_KEY)
    assert response.status_code == 422
    error = response.json()
    assert error["detail"] == "Badly formed request."
    assert where in [problem["where"] for problem in error["problems"]]
    assert all(problem["problem"] for problem in error["problems"])
    assert "zanzibar" not in response.text.lower()


def test_a_body_that_is_not_json_is_rejected(client):
    response = client.post("/score", content=b'{"transactions": [ZANZIBAR', headers=WITH_KEY | {"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"] == "Badly formed request."
    assert "zanzibar" not in response.text.lower()


def test_transaction_data_is_never_logged_or_saved(client, model_dir, caplog, capsys, monkeypatch):
    files_before = sorted((path.name, path.stat().st_mtime_ns) for path in model_dir.iterdir())
    with caplog.at_level(logging.DEBUG):
        assert client.post("/score", json={"transactions": TRANSACTIONS}, headers=WITH_KEY).status_code == 200
        assert client.post("/score", json=changed(amount="ZANZIBAR dollars"), headers=WITH_KEY).status_code == 422
        assert client.post("/score", json={"transactions": TRANSACTIONS}).status_code == 401

        def fail(transactions, saved):
            raise ValueError(f"could not use {transactions[0]}")

        monkeypatch.setattr(api, "score_plaid_transactions", fail)
        response = client.post("/score", json={"transactions": TRANSACTIONS}, headers=WITH_KEY)
        assert response.status_code == 500
        assert response.json() == {"detail": "Scoring failed."}

    output = capsys.readouterr()
    written = (caplog.text + output.out + output.err).lower()
    assert "scoring failed: valueerror" in written  # the failure is logged, by type only
    for private in ("zanzibar", "usual 1", "large pending", "account a", "1800", "950", KEY):
        assert private not in written
    assert sorted((path.name, path.stat().st_mtime_ns) for path in model_dir.iterdir()) == files_before
