# Scoring API

A small FastAPI app that scores one user's Plaid transactions with the saved model. It runs locally only: `/score` and `/explain` are not public. The only public API is the separate [demo](demo-api.md).

```bash
cp .env.example .env                        # then set FRAUD_API_KEY in .env to a long random string
set -a && source .env && set +a
.venv/bin/uvicorn fraud_detector.api:create_app --factory --port 8000
```

The API refuses to start if `FRAUD_API_KEY` is unset or still the placeholder, or if there is no saved model.

- `GET /health` says whether the model is loaded. It needs no key.
- `POST /score` needs the key in an `X-API-Key` header. Send one user's full list of Plaid transactions, not only the new ones: each purchase is judged against the earlier ones in the same request.
- `POST /explain` needs the same key. It explains up to 5 of those transactions; see [Explaining alerts](#explaining-alerts).

```bash
curl -s localhost:8000/score -H "X-API-Key: $FRAUD_API_KEY" -H "Content-Type: application/json" -d '{
  "transactions": [
    {"transaction_id": "t1", "account_id": "a1", "amount": 42.5, "date": "2026-03-01",
     "merchant_name": "Corner Shop", "payment_channel": "in store",
     "personal_finance_category": {"primary": "FOOD_AND_DRINK", "detailed": "FOOD_AND_DRINK_GROCERIES"}},
    {"transaction_id": "t2", "account_id": "a1", "amount": 1800, "date": "2026-03-02",
     "personal_finance_category": {"primary": "RENT_AND_UTILITIES", "detailed": "RENT_AND_UTILITIES_RENT"}}
  ]
}'
```

```json
{"purchases": [{"transaction_id": "t1", "score": 0.0019, "alert": false, "not_enough_history": true, "habit_rule_applied": false, "large_purchase_rule_applied": false}],
 "skipped": [{"transaction_id": "t2", "reason": "rent"}]}
```

`not_enough_history` is true when the account has no purchase on an earlier day in the request. The score is still returned, but `alert` is always false. See [No alerts on a card's first day](alert-rules.md#no-alerts-on-a-cards-first-day).

`habit_rule_applied` is true when the purchase would have alerted but matches the user's habit at that merchant, so `alert` is false. The score is still returned. See [No alerts on a user's habits](alert-rules.md#no-alerts-on-a-users-habits).

`large_purchase_rule_applied` is true when the model did not flag the purchase but the large purchase rule did, so `alert` is true with a score below the threshold. See [Alerts on unusually large purchases](alert-rules.md#alerts-on-unusually-large-purchases).

Each transaction needs `transaction_id`, `account_id`, `amount` and `date`. The API also reads `authorized_date`, `merchant_name`, `name`, `payment_channel`, `personal_finance_category`, `pending` and `pending_transaction_id`, and ignores every other field. A badly formed request gets a 422 that says where the problem is without repeating what was sent. A request holds at most 20,000 transactions.

Transaction data is never logged or saved: it is held only while the request is answered. `/score` sends nothing to any other service. The API does not serve HTTPS itself, so put it behind something that does before sending it real data.

## Explaining alerts

`POST /explain` takes the same full list of transactions plus 1 to 5 `transaction_ids`. It scores them again, under the same rules as `/score`, and returns one entry per id in the order asked:

```json
{"explanations": [
  {"transaction_id": "t9", "status": "explained",
   "alert_text": "A $950.00 in-store shopping charge on Monday, March 9, 2026 was flagged for review. ...",
   "reasons": ["The charge was $950.00.", "The amount is 24.7 times your average earlier purchase on this card."],
   "written_by": "llm"},
  {"transaction_id": "t1", "status": "not_an_alert", "alert_text": null, "reasons": [], "written_by": null}
]}
```

- `explained`: the purchase is an alert. `written_by` is `llm`, or `template` when the LLM could not be used or its text failed a check. Both are built from the same `reasons`. An alert the large purchase rule raised always uses the template and gives that rule's reasons, because the model did not flag it.
- `not_an_alert`: scored, but not an alert.
- `skipped`: not scored, for example rent. `/score` gives the reason.
- `not_found`: the id is not among the transactions sent.

Only alerts the model raised cause LLM requests: two each, one to write the text and one to check its reasons. The LLM gets 30 seconds for the whole request, and any alert not ready by then uses the template. More than 5 ids gets a 422.

**What leaves the machine:** for each explained alert the model raised, Anthropic's API receives its amount, category, date and reasons, which include spending totals. It never receives merchant names, account ids or transaction ids.

Reasons say "on this card" because history is kept per account, and the user may have others. The large purchase rule looks at every card in the request, so its reasons say "on the cards we checked".

The LLM needs credentials. Set `ANTHROPIC_API_KEY` in `.env`, or sign in with the `ant` CLI. Without either, `/explain` still works and uses the template. Notebook 04 uses the same credentials:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```
