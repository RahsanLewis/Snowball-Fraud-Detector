"""Scoring API: a small web service around ``score_plaid_transactions``.

Run it with ``uvicorn fraud_detector.api:create_app --factory``.

- ``POST /score`` takes one user's full list of Plaid transactions and returns a fraud score and
  an alert yes/no for each card purchase, whether the card had too little history to alert on,
  whether the habit rule stopped an alert, plus the transactions that were skipped and why.
- ``GET /health`` says whether the model is loaded.

The saved model is loaded once, at startup. ``/score`` needs the secret key from the
``FRAUD_API_KEY`` environment variable in the ``X-API-Key`` header; the app refuses to start
without one.

Transaction data is never logged or saved. It lives only for the length of the request, error
responses do not repeat what was sent, and a failure is logged by its type alone.
"""

from __future__ import annotations

import datetime
import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_detector.plaid import adapt_transactions
from fraud_detector.scoring import DATE_ONLY_MODEL_DIR, load_model, score_plaid_transactions

API_KEY_VARIABLE = "FRAUD_API_KEY"
API_KEY_HEADER = "X-API-Key"
API_KEY_PLACEHOLDER = "replace-with-a-long-random-string"  # the value in .env.example
MAX_TRANSACTIONS = 20_000  # per request; years of one user's history fit well inside this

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


class ScoredPurchase(BaseModel):
    transaction_id: str
    score: float  # the model's fraud score, 0 to 1
    alert: bool  # flagged for review; never a statement that it is fraud
    not_enough_history: bool  # no purchase on an earlier day on this account, so alert is always false
    habit_rule_applied: bool  # would have been an alert, but matches the user's habit at this merchant


class SkippedTransaction(BaseModel):
    transaction_id: str
    reason: str


class ScoreResponse(BaseModel):
    purchases: list[ScoredPurchase]  # oldest first
    skipped: list[SkippedTransaction]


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


def create_app(model_dir: Path = DATE_ONLY_MODEL_DIR) -> FastAPI:
    """The API. Raises if the secret key is not set; fails at startup if there is no saved model."""
    api_key = read_api_key()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.saved_model = load_model(model_dir)  # once; FileNotFoundError says how to make one
        yield

    app = FastAPI(title="Snowball Fraud Detector", lifespan=lifespan)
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

    return app
