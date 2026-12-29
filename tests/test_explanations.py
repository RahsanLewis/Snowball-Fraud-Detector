"""Tests for the explanation layer. Run with: .venv/bin/python -m pytest"""

import threading
import time
from datetime import datetime
from types import SimpleNamespace

import anthropic
import numpy as np
import pandas as pd
import pytest
from conftest import FakeLLM
from xgboost import XGBClassifier

from fraud_detector import explanations
from fraud_detector.explanations import (
    Reason,
    contributions,
    dropped_card_test,
    fact_for,
    invented_figures,
    planted_reason_test,
    reason_frequency,
    top_reasons,
    unlisted_reasons,
    transaction_summary,
    write_alert,
    write_alerts,
    write_in_parallel,
)
from fraud_detector.features import PERSONAL_FEATURES
from fraud_detector.reasons import large_purchase_reasons

VALUES = {
    "amount": 977.01, "category": "shopping_net", "payment_channel": "online", "day_of_week": 6,
    "is_weekend": 1, "day_of_month": 21, "hour": 23,
    "history_count": 1204, "amount_vs_usual": 8.34, "amount_zscore": 6.21, "amount_vs_max": 0.63,
    "amount_vs_usual_in_category": 5.5, "is_new_merchant": 1, "merchant_count": 0, "is_new_category": 0,
    "category_share": 0.071, "spend_1d": 1310.5, "count_1d": 4, "spend_7d": 1702.25,
    "spend_1d_vs_usual": 12.04, "days_since_last": 0.02,
}
SUMMARY = transaction_summary(977.01, "shopping_net", datetime(2020, 6, 21, 23, 5), time_known=True)
REASONS = [
    Reason("amount_vs_usual", "The amount is 8.3 times your average earlier purchase on this card.", 2.0),
    Reason("spend_1d", "Your purchases on this card came to $1,310.50 in the 24 hours before this charge.", 1.0),
]


CLEAN_REVIEW = '{"not_on_the_list": []}'
GOOD_ALERT = "We flagged a $977.01 online shopping charge on June 21, 2020. It is 8.3 times your average."


def reply(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])


class FakeClient:
    """Stands in for anthropic.Anthropic: gives its replies in order (writer first, then reviewer).

    A reply that is an exception is raised instead of returned.
    """

    def __init__(self, *replies):
        self.requests = []
        waiting = list(replies)

        def create(**request):
            self.requests.append(request)
            answer = waiting.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer if isinstance(answer, SimpleNamespace) else reply(answer)

        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


@pytest.mark.parametrize("to_the_day", [True, False])
def test_every_feature_has_a_fact(to_the_day):
    for feature in VALUES:
        assert fact_for(feature, VALUES, to_the_day).endswith(".")


def test_facts_state_values_exactly():
    assert fact_for("amount", VALUES, True) == "The charge was $977.01."
    assert fact_for("amount_vs_usual", VALUES, True) == (
        "The amount is 8.3 times your average earlier purchase on this card.")
    assert fact_for("amount_vs_max", VALUES, True) == "The amount is 63% of your largest earlier purchase on this card."
    assert fact_for("hour", VALUES, False) == "The charge was made in the 11 PM hour."
    assert fact_for("is_new_merchant", VALUES, True) == "You have not paid this merchant on this card before."
    assert fact_for("days_since_last", VALUES, False) == (
        "Your previous purchase on this card was 29 minutes earlier.")


@pytest.mark.parametrize("to_the_day", [True, False])
@pytest.mark.parametrize("changes", [{}, {"history_count": 0, "is_new_merchant": 0, "is_new_category": 1}])
def test_every_fact_about_history_says_it_is_about_this_card(to_the_day, changes):
    for feature in PERSONAL_FEATURES:
        assert "on this card" in fact_for(feature, VALUES | changes, to_the_day)


def test_both_prompts_say_on_this_card_must_be_kept():
    for prompt in (explanations.WRITER_PROMPT, explanations.REVIEWER_PROMPT):
        assert "You have not paid this merchant on this card before" in " ".join(prompt.split())


def test_history_facts_name_the_clock_they_were_built_on():
    assert "previous calendar day" in fact_for("spend_1d", VALUES, to_the_day=True)
    assert "24 hours before" in fact_for("spend_1d", VALUES, to_the_day=False)


def test_nothing_is_said_about_a_missing_or_unspecified_value():
    assert fact_for("amount_vs_usual", VALUES | {"amount_vs_usual": float("nan")}, True) is None
    assert fact_for("payment_channel", VALUES | {"payment_channel": "unspecified"}, True) is None


def test_top_reasons_keeps_only_features_that_pushed_towards_fraud():
    pushes = {"amount": 0.5, "spend_1d": 2.0, "is_new_merchant": -1.0, "hour": 1.0, "baseline": -5.0}
    reasons = top_reasons(VALUES, pushes, to_the_day=False, limit=2)
    assert [reason.feature for reason in reasons] == ["spend_1d", "hour"]


def test_top_reasons_moves_on_when_a_feature_has_no_fact():
    values = VALUES | {"payment_channel": "unspecified"}
    reasons = top_reasons(values, {"payment_channel": 3.0, "amount": 1.0}, to_the_day=True)
    assert [reason.feature for reason in reasons] == ["amount"]


def test_summary_leaves_the_time_out_when_the_bank_gives_none():
    when = datetime(2020, 6, 21, 23, 5)
    assert transaction_summary(977.01, "shopping_net", when, False) == (
        "A $977.01 online shopping charge on Sunday, June 21, 2020")
    assert SUMMARY.endswith("in the 11 PM hour")


def test_invented_figures():
    source = explanations.request_text(SUMMARY, REASONS)
    assert invented_figures("A $977.01 charge, 8.3 times your average, after $1,310.50 in 24 hours.", source) == []
    assert invented_figures("A $977 charge, about 8 times your average.", source) == [8.0, 977.0]


def test_llm_alert_is_used_when_it_passes_both_checks():
    client = FakeClient(GOOD_ALERT, CLEAN_REVIEW)
    alert = write_alert(SUMMARY, REASONS, client)
    assert (alert.text, alert.written_by, alert.problem) == (GOOD_ALERT, "llm", None)
    sent = client.requests[0]["messages"][0]["content"]
    assert all(reason.fact in sent for reason in REASONS)
    assert "amount_vs_usual" not in sent  # feature names and SHAP values stay out of the prompt


def test_reviewer_sees_the_facts_and_the_alert():
    client = FakeClient(GOOD_ALERT, CLEAN_REVIEW)
    write_alert(SUMMARY, REASONS, client)
    review = client.requests[1]
    assert review["system"] == explanations.REVIEWER_PROMPT
    assert review["output_config"]["format"] == explanations.REVIEW_FORMAT
    shown = review["messages"][0]["content"]
    assert GOOD_ALERT in shown and all(reason.fact in shown for reason in REASONS)


def test_unlisted_reasons_reports_what_the_reviewer_found():
    found = '{"not_on_the_list": [{"quote": "It was made overseas.", "why": "location is not listed"}]}'
    assert unlisted_reasons("It was made overseas.", SUMMARY, REASONS, FakeClient(found)) == [
        "'It was made overseas.' (location is not listed)"]
    assert unlisted_reasons(GOOD_ALERT, SUMMARY, REASONS, FakeClient(CLEAN_REVIEW)) == []


UNLISTED = '{"not_on_the_list": [{"quote": "It was made overseas.", "why": "location is not listed"}]}'


@pytest.mark.parametrize(
    "replies, problem, keeps_rejected_text",
    [
        (["We flagged a $977.01 charge, one of 3 this week."], "figures that are not in the facts: [3.0]", True),
        ([GOOD_ALERT, UNLISTED], "reasons that are not in the facts: 'It was made overseas.'", True),
        ([GOOD_ALERT, "not json"], "reason check could not run: reviewer's reply could not be read", True),
        ([GOOD_ALERT, reply("", "schema_enforcement_failed")], "reason check could not run: LLM stopped early", True),
        ([GOOD_ALERT, anthropic.APIConnectionError(request=None)], "reason check could not run", True),
        ([reply("Sorry", "refusal")], "stopped early (refusal)", False),
        (["   "], "no text", False),
        ([anthropic.APIConnectionError(request=None)], "could not be reached", False),
    ],
)
def test_template_is_used_when_the_llm_alert_cannot_be_trusted(replies, problem, keeps_rejected_text):
    alert = write_alert(SUMMARY, REASONS, FakeClient(*replies))
    assert alert.written_by == "template"
    assert problem in alert.problem
    assert (alert.rejected_text is not None) == keeps_rejected_text
    assert all(reason.fact in alert.text for reason in REASONS)
    assert invented_figures(alert.text, explanations.request_text(SUMMARY, REASONS)) == []


def test_contributions_add_up_to_the_model_score():
    rng = np.random.default_rng(0)
    features = pd.DataFrame({
        "amount": rng.gamma(2, 50, 400),
        "category": pd.Categorical(rng.choice(["home", "travel"], 400)),
        "spend_1d": np.where(rng.random(400) < 0.2, np.nan, rng.gamma(2, 80, 400)),
    })
    label = (features["amount"] > 150).astype(int)
    model = XGBClassifier(n_estimators=20, enable_categorical=True, tree_method="hist").fit(features, label)
    pushes = contributions(model, features)
    assert list(pushes.columns) == ["amount", "category", "spend_1d", "baseline"]
    np.testing.assert_allclose(pushes.sum(axis=1), model.predict(features, output_margin=True), atol=1e-4)


def test_reason_frequency_counts_top_and_strongest_reasons():
    amount, spend = Reason("amount", "The charge was $5.00.", 2.0), Reason("spend_1d", "You spent $9.00.", 1.0)
    table = reason_frequency({1: [amount, spend], 2: [spend], 3: [amount], 4: []})
    assert table.loc["amount"].tolist() == [50.0, 50.0]
    assert table.loc["spend_1d"].tolist() == [50.0, 25.0]


def test_planted_reasons_are_put_before_the_closing_sentence_and_checked():
    timeline = pd.DataFrame(
        {"amt": [977.01], "category": ["shopping_net"], "is_fraud": [1],
         "trans_date_trans_time": [pd.Timestamp("2020-06-21 23:05")]},
        index=[7],
    )
    alert_text = f"{GOOD_ALERT} Please check whether you recognize it."
    written = write_alerts(timeline, [7], {7: REASONS}, time_known=True, model="with hour",
                           client=FakeClient(alert_text, CLEAN_REVIEW))
    assert written[0]["summary"] == SUMMARY and written[0]["is_fraud"] == 1
    assert written[0]["alert"].written_by == "llm"

    planted = explanations.PLANTED_REASONS[0]
    caught = '{"not_on_the_list": [{"quote": "%s", "why": "no reason mentions a country"}]}' % planted
    client = FakeClient(caught)
    results = planted_reason_test(written, client)
    assert f"It is 8.3 times your average. {planted} Please check" in client.requests[0]["messages"][0]["content"]
    assert results.to_dict("records") == [
        {"model": "with hour", "planted": planted, "caught": True, "statements flagged": 1}
    ]
    missed = planted_reason_test(written, FakeClient(CLEAN_REVIEW))
    assert not missed["caught"].any()


def test_a_reason_without_on_this_card_is_planted_and_checked():
    alert = explanations.Alert(f"{GOOD_ALERT} Please check whether you recognize it.", "llm", REASONS)
    template = explanations.Alert("Template.", "template", REASONS)
    written = [{"model": "date only", "summary": SUMMARY, "alert": a} for a in (alert, template, alert)]
    broad = ["You have not paid this merchant before.", "The amount is 8.3 times your average earlier purchase."]
    # The second reviewer reply leaves off the full stop, which still counts as catching it.
    caught = '{"not_on_the_list": [{"quote": "%s", "why": "leaves out on this card"}]}'
    client = FakeClient(caught % broad[0], caught % broad[1].rstrip("."))
    results = dropped_card_test(written, client)
    assert results["planted"].tolist() == broad and results["caught"].all()
    assert results["feature"].tolist() == ["is_new_merchant", "amount_vs_usual"]
    first, second = (request["messages"][0]["content"] for request in client.requests)
    assert "3. You have not paid this merchant on this card before." in first  # the narrower fact is listed
    assert f"{broad[0]} Please check" in first and f"{broad[1]} Please check" in second
    assert "merchant" not in second
    assert not dropped_card_test(written, FakeClient(CLEAN_REVIEW, CLEAN_REVIEW))["caught"].any()


def test_no_request_is_started_after_the_deadline():
    client = FakeClient()
    alert = write_alert(SUMMARY, REASONS, client, deadline=time.monotonic() - 1)
    assert alert.written_by == "template" and client.requests == []


def test_an_alert_still_being_written_at_the_deadline_is_never_reviewed():
    release, replied = threading.Event(), threading.Event()

    def slow_writer(request):
        release.wait(10)
        replied.set()
        return FakeLLM.ALERT

    llm = FakeLLM(writer=slow_writer)
    before = set(threading.enumerate())
    [alert] = write_in_parallel([(SUMMARY, REASONS)], llm, seconds=0.05)
    assert alert.written_by == "template" and alert.problem == "out of time"
    background = set(threading.enumerate()) - before
    release.set()
    for thread in background:
        thread.join(10)
    assert replied.is_set() and len(llm.requests) == 1  # the writer finished late; no review followed


def test_a_slow_alert_does_not_hold_back_the_others():
    release = threading.Event()

    def writer(request):
        if "slow" in request["messages"][0]["content"]:
            release.wait(10)
        return FakeLLM.ALERT

    try:
        alerts = write_in_parallel([("A slow charge", REASONS), ("A charge", REASONS)], FakeLLM(writer), seconds=0.5)
    finally:
        release.set()
    assert [alert.written_by for alert in alerts] == ["template", "llm"]


def test_an_unexpected_failure_gives_the_template():
    [alert] = write_in_parallel([(SUMMARY, REASONS)], FakeLLM(writer=RuntimeError("boom")), seconds=5)
    assert alert.written_by == "template" and alert.problem == "unexpected RuntimeError"


# --- The large purchase rule's own facts ---

RULE = "A rule about unusually large purchases flagged this charge. Its score alone did not."
NEW = "You have no earlier purchase under this merchant's name on the cards we checked."
JUDGED = {"amount": 439.0, "limit_category": "gas_transport", "limit": 75.0, "largest_in_category": 42.0,
          "new_merchant": True, "unusual_channel": True, "channel": "online"}


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, ["The amount is 10.5 times your largest earlier fuel purchase on the cards we checked.", NEW,
          "The charge was made online, but fuel purchases are usually made in store.",
          "The amount is at or above our $75 limit for fuel purchases like this one.", RULE]),
    ({"largest_in_category": float("nan"), "unusual_channel": False, "limit": 150.0},
     ["You have no earlier fuel purchase on the cards we checked.", NEW,
      "The amount is at or above our $150 limit for fuel purchases like this one.", RULE]),
    ({"amount": 2500.0, "limit_category": "travel", "limit": 2000.0, "largest_in_category": 500.0,
      "new_merchant": False, "unusual_channel": False},
     ["The amount is 5.0 times your largest earlier travel purchase on the cards we checked.",
      "The amount is at or above our $2,000 limit for travel purchases like this one.", RULE]),
    ({"amount": 900.0, "limit_category": "travel", "limit": 800.0, "largest_in_category": 300.0, "channel": "in store"},
     ["The amount is 3.0 times your largest earlier travel purchase on the cards we checked.", NEW,
      "The charge was made in store, but travel purchases are usually made online.",
      "The amount is at or above our $800 limit for travel purchases like this one.", RULE]),
])
def test_the_large_purchase_rule_states_only_what_applied(changes, expected):
    assert [reason.fact for reason in large_purchase_reasons(JUDGED | changes)] == expected
