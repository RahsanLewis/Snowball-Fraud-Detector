"""Tests for the public demo API. They use the committed model, not the small one in conftest."""

import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud_detector import demo_api
from fraud_detector.demo_api import (
    DEMO_SITE, MAX_BODY_BYTES, REQUESTS_PER_VISITOR, SCORE_PATH, RateLimiter, create_demo_app, load_checked_model,
    visitor_of,
)
from fraud_detector.demo_shopper import NEW_MERCHANT, PURCHASE_DATE, USUAL_MERCHANTS, shopper_history
from fraud_detector.plaid import adapt_transactions
from fraud_detector.scoring import DATE_ONLY_MODEL_DIR, PREVIOUS_MODEL_DIR, load_model

ROOT = Path(__file__).resolve().parents[1]
QUIET = {"amount": 40, "category": "groceries", "channel": "in store", "used_before": True}
FLAGGED = {"amount": 400, "category": "groceries", "channel": "in store", "used_before": False}
LARGE = {"amount": 500, "category": "restaurants", "channel": "in store", "used_before": False}
ONLINE_GAS = {"amount": 439, "category": "gas", "channel": "online", "used_before": False}
HABIT = {"amount": 9, "category": "gas", "channel": "in store", "used_before": True}
FROM_THE_SITE = {"Origin": DEMO_SITE}
PREFLIGHT = FROM_THE_SITE | {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def client(clock):
    with TestClient(create_demo_app(per_visitor=1000, in_all=1000, clock=clock)) as test_client:
        yield test_client


@pytest.fixture
def limited(clock):
    """Two requests per visitor and three in all."""
    with TestClient(create_demo_app(per_visitor=2, in_all=3, clock=clock)) as test_client:
        yield test_client


# --- What it returns ---


def test_an_ordinary_purchase_is_scored_without_an_alert_or_reasons(client):
    response = client.post(SCORE_PATH, json=QUIET)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"score", "threshold", "alert", "not_enough_history", "habit_rule_applied",
                         "large_purchase_rule_applied", "reasons", "alert_text"}
    assert 0 <= body["score"] < body["threshold"]
    assert (body["alert"], body["not_enough_history"], body["habit_rule_applied"]) == (False, False, False)
    assert body["large_purchase_rule_applied"] is False
    assert body["reasons"] == [] and body["alert_text"] is None


def test_an_alert_has_reasons_and_the_template(client):
    body = client.post(SCORE_PATH, json=FLAGGED).json()
    assert body["alert"] and body["score"] >= body["threshold"] and not body["large_purchase_rule_applied"]
    assert 1 <= len(body["reasons"]) <= 4
    assert body["alert_text"].startswith("A $400.00 in-store grocery charge on Wednesday, July 1, 2026 was flagged")


@pytest.mark.parametrize("used_before", [True, False])
def test_9_dollars_of_gas_does_not_alert_even_at_a_new_station(client, used_before):
    body = client.post(SCORE_PATH, json=HABIT | {"used_before": used_before}).json()
    assert body["score"] < 0.05
    assert not body["alert"] and not body["habit_rule_applied"] and body["reasons"] == []


def test_a_purchase_the_habit_rule_stopped_has_reasons_but_no_alert_text():
    """On the previous model, because the one in use never flags the shopper's habits."""
    body = demo_api.score_demo_purchase(demo_api.DemoPurchase(**HABIT), load_model(PREVIOUS_MODEL_DIR))
    assert body.score >= body.threshold
    assert (body.alert, body.habit_rule_applied) == (False, True)
    assert body.reasons and body.alert_text is None


def test_an_alert_the_large_purchase_rule_raised_says_so_and_keeps_its_low_score(client):
    body = client.post(SCORE_PATH, json=LARGE).json()
    assert body["alert"] and body["large_purchase_rule_applied"] and body["score"] < body["threshold"]
    assert len(body["reasons"]) == 4 and "A rule about unusually large purchases" in body["reasons"][-1]
    assert all(reason in body["alert_text"] for reason in body["reasons"])
    at_a_usual_merchant = client.post(SCORE_PATH, json=LARGE | {"used_before": True}).json()
    assert at_a_usual_merchant["large_purchase_rule_applied"]
    assert len(at_a_usual_merchant["reasons"]) == 3 and "merchant" not in at_a_usual_merchant["alert_text"]


def test_439_dollars_of_online_gas_at_a_new_merchant_alerts(client):
    body = client.post(SCORE_PATH, json=ONLINE_GAS).json()
    assert body["alert"] and body["large_purchase_rule_applied"] and body["score"] < body["threshold"]
    assert body["reasons"] == [
        "The amount is 10.5 times your largest earlier fuel purchase on the cards we checked.",
        "You have no earlier purchase under this merchant's name on the cards we checked.",
        "The charge was made online, but fuel purchases are usually made in store.",
        "The amount is at or above our $75 limit for fuel purchases like this one.",
        "A rule about unusually large purchases flagged this charge. Its score alone did not.",
    ]
    assert body["alert_text"].startswith("A $439.00 gas and transport charge on Wednesday, July 1, 2026 was flagged")


def test_no_choice_is_ever_called_fraud(client):
    for category, channel in USUAL_MERCHANTS:
        for used_before in (True, False):
            for amount in (1, 9, 400, 1000):
                response = client.post(SCORE_PATH, json={
                    "amount": amount, "category": category, "channel": channel, "used_before": used_before})
                assert response.status_code == 200
                assert "fraud" not in response.text.lower()


# --- Same scores as the Mac that trained the model ---


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("check_demo_scores", ROOT / "scripts" / "check_demo_scores.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_examples_score_as_they_did_on_the_mac(checker, capsys):
    assert checker.main([]) == 0
    assert "10 of 10 examples match" in capsys.readouterr().out


def test_the_check_fails_when_a_score_or_a_rule_differs(checker, tmp_path, monkeypatch, capsys):
    examples = json.loads(checker.EXAMPLES_FILE.read_text())
    examples[0]["expected"]["score"] += 1e-5
    examples[1]["expected"]["alert"] = not examples[1]["expected"]["alert"]
    changed = tmp_path / "examples.json"
    changed.write_text(json.dumps(examples))
    monkeypatch.setattr(checker, "EXAMPLES_FILE", changed)
    assert checker.main([]) == 1
    assert "8 of 10 examples match" in capsys.readouterr().out


def test_the_examples_cover_a_quiet_purchase_an_alert_and_the_large_purchase_rule(checker):
    expected = [example["expected"] for example in json.loads(checker.EXAMPLES_FILE.read_text())]
    assert {(e["alert"], e["habit_rule_applied"], e["large_purchase_rule_applied"]) for e in expected} == {
        (False, False, False), (True, False, False), (True, False, True)}
    assert len(expected) <= REQUESTS_PER_VISITOR  # so the check can run against a live demo


def test_a_different_model_is_refused(tmp_path):
    for name in demo_api.MODEL_SHA256:
        (tmp_path / name).write_bytes((DATE_ONLY_MODEL_DIR / name).read_bytes() + b"\n")
    with pytest.raises(RuntimeError, match="not the model this demo was built with"):
        load_checked_model(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_checked_model(tmp_path / "missing")


# --- The shopper ---


def test_the_shoppers_history_is_fixed_and_all_before_the_visitors_purchase():
    history = shopper_history()
    assert history == shopper_history()
    assert all(purchase["date"] < PURCHASE_DATE.isoformat() for purchase in history)
    adapted = adapt_transactions(history)
    assert len(adapted.timeline) == len(history) and adapted.skipped.empty
    assert {purchase["merchant_name"] for purchase in history} == set(USUAL_MERCHANTS.values())
    assert NEW_MERCHANT not in USUAL_MERCHANTS.values()


# --- What it does not have ---


def test_only_health_and_demo_score_exist(client):
    assert {route.path for route in client.app.routes} == {"/health", SCORE_PATH}
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    for path in ("/score", "/explain", "/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
        assert client.post(path, json={}).status_code == 404


def test_it_starts_without_the_llm_package_or_any_secret():
    code = (
        "import sys; sys.modules['anthropic'] = None\n"  # importing it now fails
        "from fraud_detector.demo_api import *\n"
        "saved = load_checked_model(); create_demo_app()\n"
        "result = score_demo_purchase(DemoPurchase(amount=400, category='groceries', channel='in store',"
        " used_before=False), saved)\n"
        "assert result.alert and result.alert_text\n"
        "assert 'fraud_detector.api' not in sys.modules and 'fraud_detector.explanations' not in sys.modules\n"
    )
    source = str(Path(demo_api.__file__).resolve().parents[1])
    clean = {"PATH": os.environ["PATH"], "PYTHONPATH": source}
    done = subprocess.run([sys.executable, "-c", code], env=clean, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_servers_packages_match_the_main_ones_and_leave_out_the_llm():
    def pins(name):
        return dict(re.findall(r"^([\w-]+)==([\w.]+)", (ROOT / name).read_text(), re.MULTILINE))

    main, demo = pins("requirements.txt"), pins("requirements-demo.txt")
    assert "anthropic" not in demo
    assert demo["xgboost-cpu"] == demo["xgboost"] == main["xgboost"]
    assert all(main[name] == version for name, version in demo.items() if name in main)


# --- What it accepts ---


@pytest.mark.parametrize("change", [
    {"amount": 0.99}, {"amount": 1000.01}, {"amount": -5}, {"amount": "40"}, {"amount": True}, {"amount": None},
    {"category": "Secret Shop"}, {"channel": "by phone"}, {"used_before": "yes"}, {"used_before": 1},
    {"merchant_name": "Secret Shop"}, {"Secret Shop": 1},
])
def test_anything_else_is_refused_without_repeating_it(client, change):
    response = client.post(SCORE_PATH, json=QUIET | change)
    assert response.status_code == 422
    for sent in ("Secret", "by phone", "yes", "1000.01"):
        assert sent not in response.text


def test_every_field_is_needed_and_the_body_must_be_json(client):
    for field in QUIET:
        assert client.post(SCORE_PATH, json={k: v for k, v in QUIET.items() if k != field}).status_code == 422
    for content in ("not json", "[]", "", '{"amount": NaN}'):
        assert client.post(SCORE_PATH, content=content,
                           headers={"Content-Type": "application/json"}).status_code == 422


def test_the_limits_of_the_amount_are_allowed_and_cents_are_rounded(client):
    for amount in (1, 1000):
        assert client.post(SCORE_PATH, json=QUIET | {"amount": amount}).status_code == 200
    assert "$400.12 " in client.post(SCORE_PATH, json=FLAGGED | {"amount": 400.1234}).json()["alert_text"]


def test_a_large_body_is_refused_whether_or_not_its_size_is_declared(client):
    padded = json.dumps(QUIET) + " " * MAX_BODY_BYTES
    assert client.post(SCORE_PATH, content=padded).status_code == 413
    in_pieces = (piece.encode() for piece in (padded[:600], padded[600:]))
    response = client.post(SCORE_PATH, content=in_pieces, headers=FROM_THE_SITE)
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == DEMO_SITE


# --- Rate limits ---


def test_over_the_limit_gets_429_with_a_retry_after_the_demo_site_can_read(limited, clock):
    for _ in range(2):
        assert limited.post(SCORE_PATH, json=QUIET, headers=FROM_THE_SITE).status_code == 200
    clock.now += 20
    response = limited.post(SCORE_PATH, json=QUIET, headers=FROM_THE_SITE)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "40"
    assert response.json()["retry_after"] == 40
    assert response.headers["access-control-allow-origin"] == DEMO_SITE
    assert "retry-after" in response.headers["access-control-expose-headers"].lower()
    clock.now += 40
    assert limited.post(SCORE_PATH, json=QUIET).status_code == 200


def test_health_and_preflight_never_count_and_are_never_limited(limited):
    def all_answered():
        for _ in range(10):
            assert limited.get("/health", headers=FROM_THE_SITE).status_code == 200
            assert limited.options(SCORE_PATH, headers=PREFLIGHT).status_code == 200

    all_answered()
    assert [limited.post(SCORE_PATH, json=QUIET).status_code for _ in range(3)] == [200, 200, 429]
    all_answered()


def test_badly_formed_requests_count_too(limited):
    assert [limited.post(SCORE_PATH, json={}).status_code for _ in range(3)] == [422, 422, 429]


def test_the_limiter_counts_each_visitor_and_everyone(clock):
    limiter = RateLimiter(per_visitor=2, in_all=3, clock=clock)
    assert [limiter.seconds_to_wait("a") for _ in range(3)] == [0, 0, 60]
    clock.now += 10
    assert limiter.seconds_to_wait("b") == 0  # "a" being refused does not use up the shared limit
    assert limiter.seconds_to_wait("c") == 50
    assert len(limiter.accepted) == 3  # refused visitors are not held in memory
    clock.now += 49.5
    assert limiter.seconds_to_wait("c") == 1  # never 0 while still refused
    clock.now += 1
    assert limiter.seconds_to_wait("c") == 0


def test_addresses_of_one_ipv6_network_are_one_visitor():
    def visitor(host):
        return visitor_of({"client": (host, 1)})

    assert visitor("2001:db8:1:2::1") == visitor("2001:db8:1:2:ffff::9") != visitor("2001:db8:1:3::1")
    assert visitor("192.0.2.1") != visitor("192.0.2.2")
    assert visitor_of({"client": None}) == "unknown"


# --- CORS and logging ---


@pytest.mark.parametrize("origin, allowed", [
    (DEMO_SITE, True),
    ("http://localhost:3000", True), ("http://127.0.0.1:5173", True), ("http://localhost", True),
    ("https://127.0.0.1:3000", True), ("https://localhost:8443", True), ("https://localhost", True),
    ("https://localhost.evil.com", False), ("https://localhost.evil.com:3000", False),
    ("https://127.0.0.1.evil.com", False), ("https://127.0.0.1:3000.evil.com", False),
    ("https://evil.com/https://localhost:3000", False), ("https://evil-localhost:3000", False),
    ("https://localhost@evil.com", False), ("https://localhost:3000@evil.com", False),
    ("https://127a0b0c1:3000", False), ("https://127.0.0.2:3000", False), ("https://localhost:port", False),
    ("ftp://localhost:3000", False), ("httpss://localhost:3000", False), ("null", False),
    ("https://example.com", False), (DEMO_SITE + ".example.com", False), ("http://localhost.example.com", False),
    ("http://localhost:3000.example.com", False), ("https://other.vercel.app", False),
])
def test_only_the_demo_site_and_local_development_may_call_it_from_a_browser(client, origin, allowed):
    preflight = client.options(SCORE_PATH, headers=PREFLIGHT | {"Origin": origin})
    assert preflight.status_code == (200 if allowed else 400)
    response = client.post(SCORE_PATH, json=QUIET, headers={"Origin": origin})
    for answer in (preflight, response):
        assert answer.headers.get("access-control-allow-origin") == (origin if allowed else None)


def test_nothing_a_visitor_sends_is_logged(client, caplog, capsys, monkeypatch):
    with caplog.at_level(logging.DEBUG):
        client.post(SCORE_PATH, json=FLAGGED | {"amount": 432.19})
        client.post(SCORE_PATH, json=QUIET | {"category": "Secret Shop"})

        def fail(purchase, saved):
            raise ValueError(f"could not score {purchase.amount}")

        monkeypatch.setattr(demo_api, "score_demo_purchase", fail)
        response = client.post(SCORE_PATH, json=FLAGGED | {"amount": 432.19}, headers=FROM_THE_SITE)
    assert response.status_code == 500 and "432" not in response.text
    output = capsys.readouterr()
    written = caplog.text + output.out + output.err
    assert "Demo scoring failed: ValueError" in written
    for sent in ("432", "Secret", "groceries", "testclient"):
        assert sent not in written
