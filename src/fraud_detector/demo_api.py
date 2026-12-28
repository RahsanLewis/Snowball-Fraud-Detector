"""Public demo API: scores one made-up purchase with the real saved model. Separate from ``api.py``.

Run it with ``uvicorn fraud_detector.demo_api:create_demo_app --factory --no-access-log``.

- ``POST /demo/score`` takes an amount, a category, online or in store, and whether the shopper has
  used the merchant before. It adds that purchase to the invented history in ``demo_shopper.py`` and
  scores it with ``score_plaid_transactions``, so the model and all three alert rules are the real ones.
- ``GET /health`` says whether the model is loaded.

It has no key, needs no secret and never calls an LLM: alerts use the template. Nothing a visitor
sends is logged or saved, and error responses do not repeat it. Visitors' addresses are held in
memory for up to a minute, only to count requests.

Rate limits cover ``POST /demo/score`` alone. ``/health`` and the browser's CORS preflight requests
never count towards them.
"""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fraud_detector.demo_shopper import PURCHASE_ID, Category, Channel, shopper_history, visitor_purchase
from fraud_detector.features import CLOCKS
from fraud_detector.plaid import adapt_transactions
from fraud_detector.reasons import (
    contributions, large_purchase_reasons, reasons_for_alerts, summary_for, template_alert,
)
from fraud_detector.scoring import (
    DATE_ONLY_MODEL_DIR, DETAILS_FILE, MODEL_FILE, SavedModel, largest_earlier_purchase, load_model, model_inputs,
    score_plaid_transactions,
)

# The model committed to git. After retraining, update these and tests/demo_examples.json together.
MODEL_SHA256 = {
    MODEL_FILE: "b409bbd936147387c0c4e1a08f30cac3f51f3c200777e9fc9ab8555cd8024fbf",
    DETAILS_FILE: "548a2534cbf51ad7ea6b4b20d5828f439c0e9e1afe51a79159ca76a3810d0a89",
}

DEMO_SITE = "https://snowball-demo-navy.vercel.app"
LOCAL_DEVELOPMENT = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"  # any port; must match the whole origin

SCORE_PATH = "/demo/score"
MIN_AMOUNT, MAX_AMOUNT = 1.0, 1000.0  # dollars
MAX_BODY_BYTES = 1024
WINDOW_SECONDS = 60.0
REQUESTS_PER_VISITOR = 10  # per window
REQUESTS_IN_ALL = 60  # per window; holds even if a visitor's address can be faked

logger = logging.getLogger(__name__)


class DemoPurchase(BaseModel):
    """What a visitor picks. There is no free text, and unknown fields are refused."""

    model_config = ConfigDict(extra="forbid", strict=True)

    amount: float = Field(ge=MIN_AMOUNT, le=MAX_AMOUNT, allow_inf_nan=False)  # rounded to the cent
    category: Category
    channel: Channel
    used_before: bool  # whether the shopper has bought from this merchant before


class DemoScore(BaseModel):
    score: float  # the model's score, 0 to 1
    threshold: float  # a score at or above this is an alert, unless a rule stops it; a rule can also alert below it
    alert: bool  # flagged for review; never a statement about what the purchase is
    not_enough_history: bool  # always false here, because the shopper has a history
    habit_rule_applied: bool  # would have been an alert, but matches the shopper's habit at this merchant
    large_purchase_rule_applied: bool  # this rule raised the alert; the score is below the threshold
    reasons: list[str]  # plain facts, strongest first; empty unless an alert or stopped by the habit rule
    alert_text: str | None  # the template alert, only for an alert


class Health(BaseModel):
    status: str
    model_loaded: bool


def score_demo_purchase(purchase: DemoPurchase, saved: SavedModel) -> DemoScore:
    """Score the visitor's purchase against the shopper's history, with the real model and rules."""
    chosen = visitor_purchase(purchase.category, purchase.channel, purchase.used_before, round(purchase.amount, 2))
    transactions = [*shopper_history(), chosen]
    scored = score_plaid_transactions(transactions, saved)
    [row] = scored.index[scored["transaction_id"] == PURCHASE_ID]
    result = scored.loc[row]
    alert, habit_rule_applied = bool(result["alert"]), bool(result["habit_rule_applied"])
    large_purchase_rule_applied = bool(result["large_purchase_rule_applied"])

    reasons = []
    alert_text = None
    if alert or habit_rule_applied:
        timeline = adapt_transactions(transactions).timeline  # same rows, in the same order, as ``scored``
        if large_purchase_rule_applied:
            reasons = large_purchase_reasons(timeline.at[row, "amt"], largest_earlier_purchase(timeline)[row])
        else:
            inputs = model_inputs(timeline, saved)[saved.features].loc[[row]]
            to_the_day = saved.clock is None or CLOCKS[saved.clock]
            reasons = reasons_for_alerts(inputs, contributions(saved.model, inputs), to_the_day)[row]
    if alert:
        alert_text = template_alert(summary_for(timeline, row, time_known=False), reasons)
    return DemoScore(
        score=float(result["score"]),
        threshold=saved.threshold,
        alert=alert,
        not_enough_history=bool(result["not_enough_history"]),
        habit_rule_applied=habit_rule_applied,
        large_purchase_rule_applied=large_purchase_rule_applied,
        reasons=[reason.fact for reason in reasons],
        alert_text=alert_text,
    )


def load_checked_model(directory: Path = DATE_ONLY_MODEL_DIR) -> SavedModel:
    """The saved model, after checking it is byte for byte the one the demo was built with."""
    for name, expected in MODEL_SHA256.items():
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{name} is missing from {directory}.")
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"{name} is not the model this demo was built with. See MODEL_SHA256.")
    return load_model(directory)


# --- Limits -----------------------------------------------------------------------------------


class RateLimiter:
    """Counts accepted requests in the last ``WINDOW_SECONDS``, per visitor and in all, in memory.

    Refused requests are not counted, so waiting as long as told is always enough for one visitor,
    and no more than ``in_all`` addresses are ever held.
    """

    def __init__(self, per_visitor: int, in_all: int, clock: Callable[[], float] = time.monotonic):
        self.per_visitor, self.in_all, self.clock = per_visitor, in_all, clock
        self.accepted: deque[tuple[float, str]] = deque()  # when and who, oldest first

    def seconds_to_wait(self, visitor: str) -> int:
        """0 if the request is accepted, and then counted. Otherwise whole seconds until it would be."""
        now = self.clock()
        while self.accepted and self.accepted[0][0] <= now - WINDOW_SECONDS:
            self.accepted.popleft()
        own = [when for when, who in self.accepted if who == visitor]
        blocked_by = []
        if len(own) >= self.per_visitor:
            blocked_by.append(own[0])
        if len(self.accepted) >= self.in_all:
            blocked_by.append(self.accepted[0][0])
        if blocked_by:
            return max(1, math.ceil(max(blocked_by) + WINDOW_SECONDS - now))
        self.accepted.append((now, visitor))
        return 0


def visitor_of(scope: Scope) -> str:
    """Who to count a request against. One IPv6 user has a whole /64 of addresses, so those count as one."""
    host = scope["client"][0] if scope.get("client") else "unknown"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host[:64]
    if address.version == 6:
        return str(ipaddress.ip_network((int(address), 64), strict=False))
    return host


class ScoreLimits:
    """Applies the rate limits and the size limit to ``POST /demo/score``, before the body is parsed.

    Everything else passes straight through, uncounted. It sits inside the CORS middleware, which
    answers preflight requests itself and adds its headers to the refusals made here.
    """

    def __init__(self, app: ASGIApp, limiter: RateLimiter):
        self.app, self.limiter = app, limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != SCORE_PATH:
            return await self.app(scope, receive, send)

        wait = self.limiter.seconds_to_wait(visitor_of(scope))
        if wait:
            refusal = JSONResponse({"detail": "Too many requests. Try again shortly.", "retry_after": wait},
                                   status_code=429, headers={"Retry-After": str(wait)})
            return await refusal(scope, receive, send)

        body, more = b"", True
        while more:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body, more = body + message.get("body", b""), message.get("more_body", False)
            if len(body) > MAX_BODY_BYTES:
                refusal = JSONResponse({"detail": f"The request is over {MAX_BODY_BYTES} bytes."}, status_code=413,
                                       headers={"Connection": "close"})
                return await refusal(scope, receive, send)

        unread = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive_again() -> Message:
            return unread.pop() if unread else await receive()

        await self.app(scope, receive_again, send)


# --- The app ----------------------------------------------------------------------------------


def create_demo_app(
    model_dir: Path = DATE_ONLY_MODEL_DIR,
    per_visitor: int = REQUESTS_PER_VISITOR,
    in_all: int = REQUESTS_IN_ALL,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """The demo app. Fails at startup if the saved model is missing or not the expected one."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.saved_model = load_checked_model(model_dir)
        yield

    # No docs pages: /health and /demo/score are the only routes.
    app = FastAPI(title="Snowball demo", lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None)
    # The last one added runs first, so CORS wraps the limits.
    app.add_middleware(ScoreLimits, limiter=RateLimiter(per_visitor, in_all, clock))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[DEMO_SITE],
        allow_origin_regex=LOCAL_DEVELOPMENT,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],  # without this the browser hides it from the page
    )

    @app.exception_handler(RequestValidationError)
    async def badly_formed(request: Request, error: RequestValidationError) -> JSONResponse:
        # Names only the demo's own fields: an unknown field's name is something the visitor sent.
        problems = []
        for problem in error.errors():
            field = problem["loc"][-1] if problem["loc"][-1] in DemoPurchase.model_fields else "request"
            what = "Unknown field." if problem["type"] == "extra_forbidden" else problem["msg"]
            problems.append({"where": field, "problem": what})
        return JSONResponse(status_code=422, content={"detail": "Badly formed request.", "problems": problems})

    @app.get("/health")
    def health(request: Request) -> Health:
        loaded = getattr(request.app.state, "saved_model", None) is not None
        return Health(status="ok" if loaded else "model not loaded", model_loaded=loaded)

    @app.post(SCORE_PATH)
    def demo_score(purchase: DemoPurchase, request: Request) -> DemoScore:
        try:
            return score_demo_purchase(purchase, request.app.state.saved_model)
        except Exception as error:
            # The error's message could quote what was sent, so only its type is logged.
            logger.error("Demo scoring failed: %s", type(error).__name__)
            raise HTTPException(status_code=500, detail="Scoring failed.") from None

    return app
