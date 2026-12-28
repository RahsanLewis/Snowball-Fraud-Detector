"""Explanation layer: turn a flagged transaction's top reasons into a short alert for the user.

The pipeline has four steps, and only the third involves an LLM:

1. ``contributions`` asks XGBoost how much each feature pushed this transaction's score up or down
   (SHAP values, computed exactly by the trees themselves).
2. ``top_reasons`` keeps the features that pushed hardest towards fraud and states each one as a
   fact, in code. "amount_vs_usual = 8.3" becomes "The amount is 8.3 times your average earlier
   purchase on this card." The LLM never sees a feature name or a SHAP value, only these sentences.
3. ``write_alert`` asks the LLM to turn the facts into a short alert.
4. The alert is checked twice. Every figure in it must appear in the facts it was given (checked in
   code), and every reason it gives must be one of those facts (checked by a second LLM request
   that sees the facts and the alert). If either check fails or cannot run, a plain alert built
   from the same facts is used instead.

Nothing that identifies the cardholder or the merchant is sent to the LLM.

History is kept per card, so every fact about it says "on this card": the user may have other cards.

Steps 1 and 2 and the template are in ``reasons.py``, which never imports the LLM's package.

An alert raised by the large purchase rule skips steps 1, 3 and 4: the model did not flag it, so the
LLM's prompts would be untrue. It always gets the template, built from the rule's own facts.

Below those steps are the same things done for a user's Plaid transactions
(``explain_plaid_transactions``, used by the API) and for many alerts at once
(``reasons_for_alerts``, ``reason_frequency``, ``write_alerts``), and two tests of the reason check
itself (``planted_reason_test``, ``dropped_card_test``).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any

import anthropic
import pandas as pd

from fraud_detector.features import CLOCKS
from fraud_detector.plaid import adapt_transactions
from fraud_detector.reasons import (  # some only so notebooks and tests can import them from here
    CATEGORY_NAMES, MAX_REASONS, ON_THIS_CARD, Reason, contributions, fact_for, large_purchase_reasons,
    reasons_for_alerts, summary_for, template_alert, top_reasons, transaction_summary,
)
from fraud_detector.scoring import (
    SavedModel, largest_earlier_purchase, model_inputs, score_plaid_transactions,
)

MODEL = "claude-opus-5-6"
LLM_SECONDS = 30.0  # explain_plaid_transactions waits this long for all its alerts together

# --- 3. Write the alert ----------------------------------------------------------------------

WRITER_PROMPT = """\
You write fraud alerts for Snowball, an app that helps people pay off debt. A fraud model has \
flagged one of the user's card transactions, and the user will read your alert as a notification \
in the app. They need to know which transaction it is and why it was flagged, so they can decide \
whether they recognize it.

Each request gives you the transaction and a numbered list of reasons the model flagged it, \
strongest first. That list is the complete explanation: the model looked at nothing else. Every \
reason you give in the alert must be one of the numbered reasons. A reason that is not on the \
list is invented, and an invented reason in a fraud alert is worse than a short alert, because \
the user may act on it. A second reviewer compares your alert with the list and rejects it if it \
gives any reason that is not there. Concretely:

- Give no reason, context, guess about what happened, or general knowledge about fraud that is \
not on the list. If the list is short, the alert is short.
- Copy every figure exactly as written (amounts, counts, ratios, percentages, dates, times). Do \
not round, convert or combine them, and do not introduce any figure that is not in the request.
- You may rephrase a listed reason into plainer words, such as explaining a statistical term, and \
you may leave out a weaker reason if the alert reads better without it. Do not strengthen a \
reason: only call something high, unusual, late or new when that reason's own figures show it.
- When a reason says "on this card", the alert must say "on this card" for that reason too. The \
user may have other cards that the model did not look at, so "You have not paid this merchant \
before" claims more than "You have not paid this merchant on this card before". Say it for every \
such reason you give, even when that repeats the words; do not leave it to be understood from \
another sentence.
- The transaction was flagged, not confirmed as fraud. Do not say or imply that it is fraud.

Write two to four sentences of plain text addressed to the user as "you", in US spelling, starting \
with which transaction was flagged. Finish by asking them to check whether they recognize the \
charge. Do not suggest any other action, because you do not know what the app offers. Reply with \
the alert only.
"""

REVIEWER_PROMPT = """\
You review fraud alerts before they are shown to users of Snowball, a debt payoff app. A fraud \
model flagged a card transaction, and a writer turned the model's reasons into a short alert. \
Your job is to find any reason in the alert that the model did not give.

Each request has the transaction, the numbered list of reasons the model gave, and the alert. \
The list is the complete explanation: the model looked at nothing else. Go through the alert \
statement by statement and report every statement that gives a reason for the flag, or says \
something about the transaction, the user or their history, that neither the transaction line \
nor a listed reason states.

Report:
- a reason, cause or circumstance that is not on the list, however plausible it sounds;
- a description stronger than the listed reason supports, such as "unusually late" for a reason \
that only gives the hour, or "far more than usual" for a reason whose figure is close to normal;
- a statement about the user's history or spending that leaves out "on this card" when the listed \
reason says it. The user may have other cards that the model did not look at, so "You have not paid \
this merchant before" is a broader claim than the listed "You have not paid this merchant on this \
card before", and must be reported. It counts as said only if the words apply to that same \
statement, such as one "on this card" covering two comparisons in one sentence;
- a figure that differs from the list;
- any statement or implication that the transaction is fraud, or a guess about what happened;
- advice beyond asking the user to check whether they recognize the charge.

Do not report:
- a listed reason put into plainer words, or a statistical term explained, as long as any "on this \
card" is kept;
- two listed reasons joined in one sentence without adding anything;
- words about how much a listed reason counted ("the main reason", "also played a part");
- a description that a listed reason's own figure clearly shows, such as calling an amount large \
when it is 16.8 times the user's average;
- the opening that says which transaction was flagged, or the closing request to check it;
- a listed reason that the alert leaves out.

For each statement you report, quote it exactly from the alert and say briefly what is not on \
the list. If every statement is covered, report nothing.
"""

REVIEW_FORMAT = {
    "type": "json_schema",
    "schema": {
        "type": "object",
        "properties": {
            "not_on_the_list": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"quote": {"type": "string"}, "why": {"type": "string"}},
                    "required": ["quote", "why"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["not_on_the_list"],
        "additionalProperties": False,
    },
}


def request_text(summary: str, reasons: list[Reason]) -> str:
    listed = "\n".join(f"{number}. {reason.fact}" for number, reason in enumerate(reasons, start=1))
    return f"Transaction: {summary}.\n\nReasons the model flagged it, strongest first:\n{listed}"


@dataclass(frozen=True)
class Alert:
    text: str
    written_by: str  # "llm" or "template"
    reasons: list[Reason]
    problem: str | None = None  # why the template was used, when it was
    rejected_text: str | None = None  # the LLM's alert, when it was written but failed a check


class NoUsableReply(Exception):
    """The LLM could not be reached or did not finish its reply."""


def ask(client: anthropic.Anthropic | None, system: str, content: str, reply_format: dict | None = None) -> str:
    """One request to the LLM. Returns its text, or raises NoUsableReply."""
    output_config = {"effort": "low"} | ({"format": reply_format} if reply_format else {})
    try:
        client = client or anthropic.Anthropic()
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=4000,  # thinking shares this budget; the reply itself is a few sentences
            output_config=output_config,
            system=system,
            messages=[{"role": "user", "content": content}],
            # If the model declines the request, the API retries it on another model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIStatusError as error:
        raise NoUsableReply(f"LLM request failed with status {error.status_code}") from error
    except anthropic.APIConnectionError as error:
        raise NoUsableReply("LLM could not be reached") from error
    except (anthropic.AnthropicError, TypeError) as error:  # TypeError: no credentials configured
        raise NoUsableReply(f"LLM client error: {error}") from error
    if response.stop_reason != "end_turn":
        raise NoUsableReply(f"LLM stopped early ({response.stop_reason})")
    text = " ".join(block.text.strip() for block in response.content if block.type == "text").strip()
    if not text:
        raise NoUsableReply("LLM returned no text")
    return text


# --- 4. Check the alert against the facts ----------------------------------------------------

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def figures(text: str) -> set[float]:
    return {float(match.rstrip(",").replace(",", "")) for match in NUMBER.findall(text)}


def invented_figures(alert: str, source: str) -> list[float]:
    """Figures in the alert that do not appear anywhere in the text the LLM was given."""
    return sorted(figures(alert) - figures(source))


def unlisted_reasons(
    alert: str, summary: str, reasons: list[Reason], client: anthropic.Anthropic | None = None
) -> list[str]:
    """Statements in the alert that give a reason not on the facts list, each as 'quote (why)'.

    A second LLM request does the comparison, so this is a careful reader, not a proof. Raises
    NoUsableReply if the review cannot be completed.
    """
    content = f"{request_text(summary, reasons)}\n\nAlert to review:\n{alert}"
    reply = ask(client, REVIEWER_PROMPT, content, REVIEW_FORMAT)
    try:
        found = json.loads(reply)["not_on_the_list"]
        return [f"{item['quote']!r} ({item['why']})" for item in found]
    except (ValueError, KeyError, TypeError) as error:
        raise NoUsableReply("reviewer's reply could not be read") from error


def write_alert(
    summary: str, reasons: list[Reason], client: anthropic.Anthropic | None = None, deadline: float | None = None
) -> Alert:
    """Have the LLM write the alert, and fall back to the template unless its text passes both checks.

    No LLM request is started once ``time.monotonic()`` reaches ``deadline``, so an alert still being
    written then is never sent for review.
    """

    def out_of_time() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def fallback(problem: str, rejected_text: str | None = None) -> Alert:
        return Alert(template_alert(summary, reasons), "template", reasons, problem, rejected_text)

    if not reasons:
        return fallback("no reasons to explain")
    if out_of_time():
        return fallback("out of time before the alert was written")
    request = request_text(summary, reasons)
    try:
        text = ask(client, WRITER_PROMPT, request)
    except NoUsableReply as problem:
        return fallback(str(problem))

    invented = invented_figures(text, request)
    if invented:
        return fallback(f"alert used figures that are not in the facts: {invented}", text)
    if out_of_time():
        return fallback("out of time before the reason check", text)
    try:
        unlisted = unlisted_reasons(text, summary, reasons, client)
    except NoUsableReply as problem:
        return fallback(f"reason check could not run: {problem}", text)
    if unlisted:
        return fallback(f"alert gave reasons that are not in the facts: {'; '.join(unlisted)}", text)
    return Alert(text, "llm", reasons)


# --- A user's Plaid transactions --------------------------------------------------------------

EXPLAINED, NOT_AN_ALERT, SKIPPED, NOT_FOUND = "explained", "not_an_alert", "skipped", "not_found"


@dataclass(frozen=True)
class Explanation:
    transaction_id: str
    status: str  # EXPLAINED, NOT_AN_ALERT, SKIPPED (not scored) or NOT_FOUND (not among the transactions)
    alert: Alert | None = None  # only when explained


def write_in_parallel(
    requests: list[tuple[str, list[Reason]]], client: anthropic.Anthropic | None, seconds: float
) -> list[Alert]:
    """``write_alert`` for each (summary, reasons) at once, waiting at most ``seconds`` for all of them.

    An alert that is late or fails in an unexpected way is the template, and so is every alert when
    there is no client. An LLM request already running when time is up is left to end on its own and
    its reply is dropped; no new one is started.
    """
    def template(summary: str, reasons: list[Reason], problem: str) -> Alert:
        return Alert(template_alert(summary, reasons), "template", reasons, problem)

    if client is None:
        return [template(*request, "no LLM client") for request in requests]
    if not requests:
        return []
    deadline = time.monotonic() + seconds
    pool = ThreadPoolExecutor(max_workers=len(requests))
    try:
        writing = [pool.submit(write_alert, *request, client, deadline) for request in requests]
        finished, _ = wait(writing, timeout=seconds)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    alerts = []
    for request, future in zip(requests, writing):
        if future not in finished:
            alerts.append(template(*request, "out of time"))
        elif future.exception() is not None:
            alerts.append(template(*request, f"unexpected {type(future.exception()).__name__}"))
        else:
            alerts.append(future.result())
    return alerts


def explain_plaid_transactions(
    transactions: list[dict[str, Any]],
    transaction_ids: list[str],
    saved: SavedModel,
    client: anthropic.Anthropic | None,
    seconds: float = LLM_SECONDS,
) -> list[Explanation]:
    """Score a user's Plaid transactions and explain each requested one that is an alert, in the order asked.

    Pass the user's whole history, as for ``score_plaid_transactions``, which decides what is an alert.
    Only alerts the model raised cause LLM requests. One raised by the large purchase rule is the
    template, with that rule's facts. With no ``client`` every alert is the template.
    """
    adapted = adapt_transactions(transactions)
    scored = score_plaid_transactions(transactions, saved)  # one row per row of the timeline, same order
    row_of = {transaction_id: row for row, transaction_id in enumerate(scored["transaction_id"])}
    skipped = set(adapted.skipped["transaction_id"])
    alert_rows = [row_of[i] for i in transaction_ids if i in row_of and scored.at[row_of[i], "alert"]]

    alerts: dict[int, Alert] = {}
    by_rule = [row for row in alert_rows if scored.at[row, "large_purchase_rule_applied"]]
    if by_rule:
        largest_earlier = largest_earlier_purchase(adapted.timeline)
        for row in by_rule:
            reasons = large_purchase_reasons(adapted.timeline.at[row, "amt"], largest_earlier[row])
            text = template_alert(summary_for(adapted.timeline, row, time_known=False), reasons)
            alerts[row] = Alert(text, "template", reasons, "raised by the large purchase rule, not the model")
    by_model = [row for row in alert_rows if row not in by_rule]
    if by_model:
        flagged = model_inputs(adapted.timeline, saved)[saved.features].loc[by_model]
        to_the_day = saved.clock is None or CLOCKS[saved.clock]
        reasons = reasons_for_alerts(flagged, contributions(saved.model, flagged), to_the_day)
        requests = [(summary_for(adapted.timeline, row, time_known=False), reasons[row]) for row in by_model]
        alerts |= dict(zip(by_model, write_in_parallel(requests, client, seconds)))

    def explanation(transaction_id: str) -> Explanation:
        if transaction_id in row_of:
            alert = alerts.get(row_of[transaction_id])
            return Explanation(transaction_id, EXPLAINED if alert else NOT_AN_ALERT, alert)
        return Explanation(transaction_id, SKIPPED if transaction_id in skipped else NOT_FOUND)

    return [explanation(transaction_id) for transaction_id in transaction_ids]


# --- Many alerts at once ----------------------------------------------------------------------


def reason_frequency(reasons: Mapping[int, list[Reason]]) -> pd.DataFrame:
    """Percentage of alerts in which each feature is among the top reasons, and in which it is the strongest."""
    among_top = Counter(reason.feature for listed in reasons.values() for reason in listed)
    strongest = Counter(listed[0].feature for listed in reasons.values() if listed)
    table = pd.DataFrame({"among top reasons": among_top, "strongest reason": strongest}).fillna(0)
    return (table / len(reasons) * 100).sort_values("among top reasons", ascending=False).round(1)


def write_alerts(
    timeline: pd.DataFrame,
    rows: Iterable[int],
    reasons: Mapping[int, list[Reason]],
    time_known: bool,
    model: str,
    client: anthropic.Anthropic | None = None,
) -> list[dict]:
    """Write a checked alert for each row. ``model`` names the fraud model that flagged them.

    The model name and the fraud label are returned for the reader and never sent to the LLM.
    """
    written = []
    for row in rows:
        summary = summary_for(timeline, row, time_known)
        alert = write_alert(summary, reasons[row], client)
        written.append({"model": model, "row": row, "is_fraud": int(timeline.at[row, "is_fraud"]),
                        "summary": summary, "alert": alert})
    return written


# --- Test the reason check with planted reasons -----------------------------------------------

# The kinds of thing an LLM might add: a made-up circumstance, general fraud knowledge, a description
# stronger than any fact, and a reason that sounds like one of the model's features.
PLANTED_REASONS = [
    "The merchant is in a country you have not shopped in before.",
    "Charges like this are a common sign of a stolen card.",
    "It was also made unusually late at night.",
    "You have also never paid this merchant before.",
]


def planted_reason_test(written: list[dict], client: anthropic.Anthropic | None = None) -> pd.DataFrame:
    """Insert one invented reason into each alert the LLM wrote and run the reason check again.

    ``written`` is the output of ``write_alerts``. The sentence goes in just before the alert's
    closing sentence. One row per alert: what was planted, whether the check caught it, and how many
    statements it flagged in all.
    """
    planted_rows = []
    for number, w in enumerate(written_by_llm(written)):
        alert = w["alert"]
        planted = PLANTED_REASONS[number % len(PLANTED_REASONS)]
        if any(reason.feature in ("is_new_merchant", "merchant_count") for reason in alert.reasons):
            planted = PLANTED_REASONS[0]  # the merchant sentence would be a listed reason here
        planted_rows.append({"model": w["model"]} | check_with_planted(w, planted, alert.reasons, client))
    return pd.DataFrame(planted_rows)


NEW_MERCHANT = Reason("is_new_merchant", fact_for("is_new_merchant", {"is_new_merchant": 1}, True), 0.0)


def dropped_card_test(written: list[dict], client: anthropic.Anthropic | None = None) -> pd.DataFrame:
    """Plant a listed reason with its "on this card" removed in each alert the LLM wrote, and check it again.

    Every other alert gets "You have not paid this merchant before.", with the narrower fact added to
    its list. The rest get one of their own reasons, or that one when none is about the card's
    history. Same columns as ``planted_reason_test``, plus the ``feature`` the reason came from.
    """
    planted_rows = []
    for number, w in enumerate(written_by_llm(written)):
        reasons = [r for r in w["alert"].reasons if r.feature not in ("is_new_merchant", "merchant_count")]
        own = [reason for reason in reasons if ON_THIS_CARD in reason.fact]
        listed = NEW_MERCHANT if number % 2 == 0 or not own else own[0]
        if listed is NEW_MERCHANT:
            reasons = [*reasons, NEW_MERCHANT]
        planted = listed.fact.replace(ON_THIS_CARD, "")
        planted_rows.append({"model": w["model"], "feature": listed.feature}
                            | check_with_planted(w, planted, reasons, client))
    return pd.DataFrame(planted_rows)


def written_by_llm(written: list[dict]) -> list[dict]:
    return [w for w in written if w["alert"].written_by == "llm"]


def check_with_planted(
    w: dict, planted: str, reasons: list[Reason], client: anthropic.Anthropic | None
) -> dict[str, Any]:
    """Run the reason check on an alert with ``planted`` put in just before its closing sentence."""
    body, closing = w["alert"].text.rsplit(". ", 1)
    try:
        found = unlisted_reasons(f"{body}. {planted} {closing}", w["summary"], reasons, client)
    except NoUsableReply as problem:
        found = [f"check could not run: {problem}"]
    # The reviewer may quote the sentence without its full stop.
    caught = any(planted.rstrip(".") in item for item in found)
    return {"planted": planted, "caught": caught, "statements flagged": len(found)}
