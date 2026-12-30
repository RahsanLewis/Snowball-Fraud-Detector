"""Scoring API: a small web service around ``score_plaid_transactions`` and the explanation layer.

Run it with ``uvicorn fraud_detector.api:create_app --factory``.

- ``POST /score`` takes one user's full list of Plaid transactions and returns a fraud score and
  an alert yes/no for each card purchase, whether the card had too little history to alert on,
  whether the habit rule stopped an alert, whether the large purchase rule raised one, plus the
  transactions that were skipped and why.
- ``POST /explain`` takes the same list plus up to MAX_EXPLAINED transaction ids, scores it again and
  returns a short alert text with its reasons for each of those ids that is an alert. This is the
  only endpoint that calls the LLM. When the LLM is down, slow or has no credentials the text is a
  template built from the same reasons. Alerts raised by the large purchase rule always use the template.
- ``GET /health`` says whether the model is loaded.

The saved model is loaded once, at startup. ``/score`` and ``/explain`` need the secret key from the
``FRAUD_API_KEY`` environment variable in the ``X-API-Key`` header; the app refuses to start
without one.

Transaction data is never logged or saved. It lives only for the length of the request, error
responses do not repeat what was sent, and a failure is logged by its type alone. ``/explain`` sends
the LLM an alert's amount, category, date and reasons, and never a merchant name or an id.
"""

from __future__ import annotations

import datetime
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import anthropic
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_detector.explanations import LLM_SECONDS, Explanation, explain_plaid_transactions
from fraud_detector.plaid import adapt_transactions
from fraud_detector.scoring import DATE_ONLY_MODEL_DIR, load_model, score_plaid_transactions

API_KEY_VARIABLE = "FRAUD_API_KEY"
API_KEY_HEADER = "X-API-Key"
API_KEY_PLACEHOLDER = "replace-with-a-long-random-string"  # the value in .env.example
MAX_TRANSACTIONS = 20_000  # per request; years of one user's history fit well inside this
MAX_EXPLAINED = 5  # transaction ids per /explain request; each alert takes two LLM requests

logger = logging.getLogger(__name__)


class PlaidCategory(BaseModel):
    primary: str | None = None
    detailed: str | None = None
    confidence_level: str | None = None


class PlaidTransaction(BaseModel):
    """The fields of a Plaid transaction the adapter reads. Any others are ignored."""

    model_config = ConfigDict(extra="ignore")

    transaction_id: str = Field(min_length=1)
    account_id: str = Field(min_length=1)
    amount: float = Field(allow_inf_nan=False)
    date: datetime.date
    authorized_date: datetime.date | None = None
    name: str | None = None
    merchant_name: str | None = None
    payment_channel: str | None = None
    personal_finance_category: PlaidCategory | None = None
    pending: bool | None = None
    pending_transaction_id: str | None = None


class ScoreRequest(BaseModel):
    """One user's full transaction history, not only the new transactions."""

    transactions: list[PlaidTransaction] = Field(max_length=MAX_TRANSACTIONS)

    @model_validator(mode="after")
    def transaction_ids_are_unique(self) -> ScoreRequest:
        ids = [transaction.transaction_id for transaction in self.transactions]
        if len(set(ids)) != len(ids):
            raise ValueError("every transaction_id must appear only once")
        return self


class ExplainRequest(ScoreRequest):
    """One user's full transaction history, and which of its transactions to explain."""

    transaction_ids: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1, max_length=MAX_EXPLAINED)

    @model_validator(mode="after")
    def requested_ids_are_unique(self) -> ExplainRequest:
        if len(set(self.transaction_ids)) != len(self.transaction_ids):
            raise ValueError("every id in transaction_ids must appear only once")
        return self


class ScoredPurchase(BaseModel):
    transaction_id: str
    score: float  # the model's fraud score, 0 to 1
    alert: bool  # flagged for review; never a statement that it is fraud
    not_enough_history: bool  # no purchase on an earlier day on this account, so alert is always false
    habit_rule_applied: bool  # would have been an alert, but matches the user's habit at this merchant
    large_purchase_rule_applied: bool  # this rule raised the alert; the model did not, so the score is low


class SkippedTransaction(BaseModel):
    transaction_id: str
    reason: str


class ScoreResponse(BaseModel):
    purchases: list[ScoredPurchase]  # oldest first
    skipped: list[SkippedTransaction]


class ExplainedTransaction(BaseModel):
    transaction_id: str
    # Only "explained" is an alert. "skipped" was not scored; "not_found" is not among the transactions sent.
    status: Literal["explained", "not_an_alert", "skipped", "not_found"]
    alert_text: str | None = None
    reasons: list[str] = []  # plain facts, strongest first
    written_by: Literal["llm", "template"] | None = None


class ExplainResponse(BaseModel):
    explanations: list[ExplainedTransaction]  # one per requested id, in the order asked


class Health(BaseModel):
    status: str
    model_loaded: bool


def read_api_key() -> str:
    """The secret key from the environment. Raises if it is missing or still the placeholder."""
    key = os.environ.get(API_KEY_VARIABLE, "").strip()
    if not key or key == API_KEY_PLACEHOLDER:
        raise RuntimeError(
            f"{API_KEY_VARIABLE} is not set. Set it to a long random string before starting the API; "
            "see .env.example."
        )
    return key


def make_llm_client() -> anthropic.Anthropic | None:
    """A client that gives up in time for the template, or None if the SDK's settings are unusable.

    Missing credentials do not fail here: each LLM request then fails at once and the template is used.
    """
    try:
        return anthropic.Anthropic(timeout=LLM_SECONDS, max_retries=0)
    except Exception as error:
        logger.warning("No LLM client, so alerts will use the template: %s", type(error).__name__)
        return None


def explained(explanation: Explanation) -> ExplainedTransaction:
    """What the caller sees. Why a template was used is left out: it can quote the LLM's rejected text."""
    answer = ExplainedTransaction(transaction_id=explanation.transaction_id, status=explanation.status)
    if explanation.alert is not None:
        answer.alert_text = explanation.alert.text
        answer.reasons = [reason.fact for reason in explanation.alert.reasons]
        answer.written_by = explanation.alert.written_by
    return answer


def create_app(model_dir: Path = DATE_ONLY_MODEL_DIR, llm_client: anthropic.Anthropic | None = None) -> FastAPI:
    """The API. Raises if the secret key is not set; fails at startup if there is no saved model.

    ``llm_client`` replaces the Anthropic client ``/explain`` uses, for tests.
    """
    api_key = read_api_key()
    # At debug level the SDK logs whole requests, which hold the facts about a transaction.
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    llm_client = llm_client or make_llm_client()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.saved_model = load_model(model_dir)  # once; FileNotFoundError says how to make one
        yield

    app = FastAPI(title="Machine Learning Fraud Detector", lifespan=lifespan)
    key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)

    def require_key(sent: str | None = Depends(key_header)) -> None:
        if sent is None or not secrets.compare_digest(sent.encode(), api_key.encode()):
            raise HTTPException(status_code=401, detail=f"Missing or wrong {API_KEY_HEADER} header.")

    @app.exception_handler(RequestValidationError)
    async def badly_formed(request: Request, error: RequestValidationError) -> JSONResponse:
        # Where the problem is and what it is, without repeating the value that was sent.
        problems = [
            {"where": ".".join(str(part) for part in problem["loc"]), "problem": problem["msg"]}
            for problem in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": "Badly formed request.", "problems": problems})

    @app.get("/health")
    def health(request: Request) -> Health:
        loaded = getattr(request.app.state, "saved_model", None) is not None
        return Health(status="ok" if loaded else "model not loaded", model_loaded=loaded)

    @app.post("/score", dependencies=[Depends(require_key)])
    def score(body: ScoreRequest, request: Request) -> ScoreResponse:
        transactions = [transaction.model_dump(mode="json") for transaction in body.transactions]
        try:
            scored = score_plaid_transactions(transactions, request.app.state.saved_model)
            skipped = adapt_transactions(transactions).skipped
        except Exception as error:
            # The error's message could quote a transaction, so only its type is logged.
            logger.error("Scoring failed: %s", type(error).__name__)
            raise HTTPException(status_code=500, detail="Scoring failed.") from None
        return ScoreResponse(
            purchases=scored.to_dict("records"),
            skipped=skipped[["transaction_id", "reason"]].to_dict("records"),
        )

    @app.post("/explain", dependencies=[Depends(require_key)])
    def explain(body: ExplainRequest, request: Request) -> ExplainResponse:
        transactions = [transaction.model_dump(mode="json") for transaction in body.transactions]
        try:
            explanations = explain_plaid_transactions(
                transactions, body.transaction_ids, request.app.state.saved_model, llm_client)
        except Exception as error:
            logger.error("Explaining failed: %s", type(error).__name__)
            raise HTTPException(status_code=500, detail="Explaining failed.") from None
        return ExplainResponse(explanations=[explained(explanation) for explanation in explanations])

    return app
