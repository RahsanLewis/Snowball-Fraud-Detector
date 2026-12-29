"""Tests for the scoring API, on a small made-up model, made-up transactions and a fake LLM only."""

import logging
import threading
from dataclasses import replace

import anthropic
import httpx2
import pytest
from conftest import FakeLLM
from fastapi.testclient import TestClient

from fraud_detector import api, explanations, scoring
from fraud_detector.api import (
    API_KEY_HEADER, API_KEY_PLACEHOLDER, API_KEY_VARIABLE, MAX_EXPLAINED, MAX_TRANSACTIONS, create_app,
)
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


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """No test here may reach the real LLM: without a fake there is no client."""
    monkeypatch.setattr(api, "make_llm_client", lambda: None)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(model_dir, monkeypatch, llm):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    with TestClient(create_app(model_dir, llm)) as test_client:
        yield test_client


def test_score_returns_each_purchase_and_the_skipped_transactions_with_reasons(client, saved):
    response = client.post("/score", json={"transactions": TRANSACTIONS}, headers=WITH_KEY)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"purchases", "skipped"}

    assert [purchase["transaction_id"] for purchase in body["purchases"]] == ["usual 1", "usual 2", "large", "usual 3"]
    assert [purchase["alert"] for purchase in body["purchases"]] == [False, False, True, False]
    assert all(set(purchase) == {"transaction_id", "score", "alert", "not_enough_history", "habit_rule_applied",
                                 "large_purchase_rule_applied"}
               for purchase in body["purchases"])
    assert [purchase["not_enough_history"] for purchase in body["purchases"]] == [True, False, False, False]
    assert not any(purchase["habit_rule_applied"] for purchase in body["purchases"])
    assert not any(purchase["large_purchase_rule_applied"] for purchase in body["purchases"])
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


# --- POST /explain ----------------------------------------------------------------------------


def ask_to_explain(client, *ids, transactions=TRANSACTIONS, headers=WITH_KEY):
    return client.post("/explain", json={"transactions": transactions, "transaction_ids": ids}, headers=headers)


def explained_large(client) -> dict:
    """The answer for "large", the one alert in TRANSACTIONS."""
    response = ask_to_explain(client, "large")
    assert response.status_code == 200
    [answer] = response.json()["explanations"]
    assert answer["status"] == "explained"
    return answer


def test_explain_returns_the_alert_text_its_reasons_and_who_wrote_it(client, llm):
    answer = explained_large(client)
    assert set(answer) == {"transaction_id", "status", "alert_text", "reasons", "written_by"}
    assert (answer["transaction_id"], answer["written_by"], answer["alert_text"]) == ("large", "llm", FakeLLM.ALERT)
    assert "The charge was $950.00." in answer["reasons"]
    assert len(llm.requests) == 2  # one to write, one to review
    assert all(fact in request["messages"][0]["content"] for fact in answer["reasons"] for request in llm.requests)


def test_only_alerts_are_explained_and_the_order_asked_for_is_kept(client, llm):
    response = ask_to_explain(client, "no such id", "usual 3", "large", "rent", "large pending")
    assert response.status_code == 200
    answers = response.json()["explanations"]
    assert [(answer["transaction_id"], answer["status"]) for answer in answers] == [
        ("no such id", "not_found"), ("usual 3", "not_an_alert"), ("large", "explained"),
        ("rent", "skipped"), ("large pending", "skipped"),
    ]
    for answer in answers:
        if answer["status"] != "explained":
            assert (answer["alert_text"], answer["reasons"], answer["written_by"]) == (None, [], None)
    assert len(llm.requests) == 2


def test_ids_that_are_not_alerts_cause_no_llm_request(client, llm):
    assert ask_to_explain(client, "usual 1", "usual 2", "rent", "refund", "no such id").status_code == 200
    assert ask_to_explain(client, "large", transactions=[]).json()["explanations"][0]["status"] == "not_found"
    assert llm.requests == []


def test_score_never_calls_the_llm(client, llm):
    assert client.post("/score", json={"transactions": TRANSACTIONS}, headers=WITH_KEY).status_code == 200
    assert llm.requests == []


def test_explain_agrees_with_score_including_both_alert_rules(saved, tmp_path, monkeypatch, llm):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    alerts_on_everything = save_model(replace(saved, threshold=0.0), tmp_path / "model")
    visits = [plaid_transaction(f"visit {day}", 10.0 + day, f"2026-03-{day:02d}") for day in (4, 2, 3, 1)]
    ids = [visit["transaction_id"] for visit in visits]
    with TestClient(create_app(alerts_on_everything, llm)) as test_client:
        scored = test_client.post("/score", json={"transactions": visits}, headers=WITH_KEY).json()["purchases"]
        answers = ask_to_explain(test_client, *ids, transactions=visits).json()["explanations"]
    alerts = {purchase["transaction_id"]: purchase["alert"] for purchase in scored}
    assert [answer["status"] == "explained" for answer in answers] == [alerts[i] for i in ids]
    # Visit 1 has no history and visit 4 is a habit.
    assert [answer["status"] for answer in answers] == ["not_an_alert", "explained", "explained", "not_an_alert"]
    # This model has no reason to flag them, so both are the template, each about its own visit.
    assert answers[1]["alert_text"].startswith("A $12.00 in-store grocery charge on Monday, March 2, 2026")
    assert answers[2]["alert_text"].startswith("A $13.00 in-store grocery charge on Tuesday, March 3, 2026")


def test_an_alert_the_large_purchase_rule_raised_gives_its_own_reasons_and_never_calls_the_llm(
        saved, tmp_path, monkeypatch, llm):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    never_alerts = save_model(replace(saved, threshold=2.0), tmp_path / "model")
    history = [
        plaid_transaction("first", 40.0, "2026-01-01"),
        plaid_transaction("other card", 250.0, "2026-02-01", account_id="account B"),
        plaid_transaction("big", 1000.0, "2026-04-10", merchant_name="Quagga Goods"),
    ]
    with TestClient(create_app(never_alerts, llm)) as test_client:
        scored = test_client.post("/score", json={"transactions": history}, headers=WITH_KEY).json()["purchases"]
        [quiet, answer] = ask_to_explain(test_client, "first", "big", transactions=history).json()["explanations"]
    assert [purchase["large_purchase_rule_applied"] for purchase in scored] == [False, False, True]
    assert scored[2]["alert"] and scored[2]["score"] < 2.0
    assert quiet["status"] == "not_an_alert"
    assert (answer["status"], answer["written_by"]) == ("explained", "template")
    assert answer["reasons"] == [
        "The amount is 4.0 times your largest earlier grocery purchase on the cards we checked.",
        "You have no earlier purchase under this merchant's name on the cards we checked.",
        "The amount is at or above our $300 limit for grocery purchases like this one.",
        "A rule about unusually large purchases flagged this charge. Its score alone did not.",
    ]
    assert answer["alert_text"].startswith("A $1,000.00 in-store grocery charge on Friday, April 10, 2026 was flagged")
    assert all(reason in answer["alert_text"] for reason in answer["reasons"])
    assert "quagga" not in str(answer).lower()
    assert llm.requests == []


def test_explain_handles_model_alerts_and_rule_alerts_together(client, monkeypatch, llm):
    history = [
        plaid_transaction("first", 40.0, "2026-01-01"),
        plaid_transaction("by model", 950.0, "2026-04-01", "GENERAL_MERCHANDISE_ELECTRONICS"),
        plaid_transaction("by rule", 2000.0, "2026-04-10", merchant_name="Quagga Goods"),
    ]
    real = scoring.score_timeline
    monkeypatch.setattr(scoring, "score_timeline", lambda timeline, saved: real(timeline, saved).assign(
        alert=timeline["transaction_id"] == "by model"))  # the only one the model flags
    answers = ask_to_explain(client, "by rule", "by model", transactions=history).json()["explanations"]
    assert [(a["transaction_id"], a["status"], a["written_by"]) for a in answers] == [
        ("by rule", "explained", "template"), ("by model", "explained", "llm")]
    assert "rule about unusually large purchases" in str(answers[0]["reasons"])
    assert "rule about unusually large purchases" not in str(answers[1]["reasons"])
    assert len(llm.requests) == 2 and "$2,000.00" not in str(llm.requests)


@pytest.mark.parametrize("broken", [
    FakeLLM(writer=anthropic.APIConnectionError(request=None)),
    FakeLLM(writer=anthropic.APITimeoutError(request=None)),
    FakeLLM(writer=TypeError("no credentials configured")),
    FakeLLM(reviewer=anthropic.APIConnectionError(request=None)),
    FakeLLM(writer="We flagged a charge, one of 73 this week."),
    FakeLLM(reviewer='{"not_on_the_list": [{"quote": "ZANZIBAR", "why": "not listed"}]}'),
    FakeLLM(writer=RuntimeError("ZANZIBAR")),
    None,
])
def test_the_template_is_returned_when_the_llm_cannot_be_used(model_dir, monkeypatch, broken):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    with TestClient(create_app(model_dir, broken)) as test_client:
        answer = explained_large(test_client)
    assert answer["written_by"] == "template"
    assert answer["alert_text"].startswith("A $950.00 in-store shopping charge on Monday, March 9, 2026 was flagged")
    assert answer["reasons"]
    assert "ZANZIBAR" not in str(answer) and "73" not in answer["alert_text"]


def test_the_template_is_returned_when_the_llm_is_slow(model_dir, monkeypatch):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    release = threading.Event()
    slow = FakeLLM(writer=lambda request: release.wait(10) and FakeLLM.ALERT)
    real = api.explain_plaid_transactions
    monkeypatch.setattr(api, "explain_plaid_transactions", lambda *args: real(*args, seconds=0.05))
    try:
        with TestClient(create_app(model_dir, slow)) as test_client:
            assert explained_large(test_client)["written_by"] == "template"
    finally:
        release.set()


@pytest.mark.parametrize("headers", [{}, {API_KEY_HEADER: "wrong"}])
def test_explain_is_refused_without_the_right_key(client, llm, headers):
    assert ask_to_explain(client, "large", headers=headers).status_code == 401
    assert llm.requests == []


@pytest.mark.parametrize("ids", [
    [], ["ZANZIBAR", "ZANZIBAR"], [""], [["ZANZIBAR"]], [f"ZANZIBAR {n}" for n in range(MAX_EXPLAINED + 1)],
])
def test_bad_or_too_many_ids_are_rejected_before_scoring(client, llm, monkeypatch, ids):
    monkeypatch.setattr(api, "explain_plaid_transactions", lambda *args: pytest.fail("must not score"))
    response = ask_to_explain(client, *ids)
    assert response.status_code == 422
    assert "zanzibar" not in response.text.lower()
    assert llm.requests == []


def test_no_name_or_id_is_sent_to_the_llm(client, llm):
    renamed = [transaction | {"transaction_id": f"id-{n}"} for n, transaction in enumerate(TRANSACTIONS)]
    [answer] = ask_to_explain(client, "id-6", transactions=renamed[:5] + renamed[6:]).json()["explanations"]
    assert answer["status"] == "explained" and len(llm.requests) == 2
    sent = str(llm.requests).lower()
    for private in ("zanzibar", "account a", "id-", KEY):
        assert private not in sent


def test_explain_logs_no_transaction_data_or_alert_text(model_dir, monkeypatch, caplog, capsys):
    """With the real SDK client at debug level, on a transport that never leaves the process."""
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    received = []

    def answer(request):
        received.append(request)
        text = FakeLLM.ALERT if len(received) == 1 else FakeLLM.CLEAN_REVIEW
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": explanations.MODEL,
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    sdk = anthropic.Anthropic(api_key="made up", max_retries=0,
                              http_client=httpx2.Client(transport=httpx2.MockTransport(answer)))
    logging.getLogger("anthropic").setLevel(logging.DEBUG)  # what ANTHROPIC_LOG=debug does
    with caplog.at_level(logging.DEBUG), TestClient(create_app(model_dir, sdk)) as test_client:
        assert explained_large(test_client)["written_by"] == "llm"
        assert len(received) == 2

        def fail(transactions, *args):
            raise ValueError(f"could not use {transactions[0]}")

        monkeypatch.setattr(api, "explain_plaid_transactions", fail)
        response = ask_to_explain(test_client, "large")
        assert response.status_code == 500
        assert response.json() == {"detail": "Explaining failed."}

    output = capsys.readouterr()
    written = (caplog.text + output.out + output.err).lower()
    assert "explaining failed: valueerror" in written
    for private in ("zanzibar", "usual 1", "account a", "950", "we flagged", "flagged it", "on this card", KEY):
        assert private not in written


def test_the_real_llm_client_gives_up_in_time_and_never_stops_the_app_starting(monkeypatch):
    monkeypatch.undo()  # the real make_llm_client
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made up")
    llm_client = api.make_llm_client()
    assert (llm_client.timeout, llm_client.max_retries) == (explanations.LLM_SECONDS, 0)

    def unusable(**settings):
        raise anthropic.AnthropicError("bad profile")

    monkeypatch.setattr(anthropic, "Anthropic", unusable)
    assert api.make_llm_client() is None
