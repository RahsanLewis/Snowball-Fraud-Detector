# Public demo API

- [Try a purchase](https://snowball-demo-navy.vercel.app/demo/alerts/try-a-purchase): make up a purchase and the real model scores it live. It runs on Render's free plan, which can take about a minute to wake up.
- [Demo](https://snowball-demo-navy.vercel.app/demo): the Snowball app with made-up data. The alerts already in it are this detector's saved output, not a live run.

A second, separate app that lets anyone score one made-up purchase with the real saved model. It is `demo_api.py`, has only the two routes below, needs no key or other secret, and never calls an LLM. `/score` and `/explain` do not exist on it.

It is deployed on Render's free plan, and the demo site's [Try a purchase](https://snowball-demo-navy.vercel.app/demo/alerts/try-a-purchase) page calls it. The server sleeps when unused and can take about a minute to wake up. The other alerts in the demo are saved output and do not come from it.

To run it on your own machine:

```bash
.venv/bin/uvicorn fraud_detector.demo_api:create_demo_app --factory --no-access-log --port 8001
curl -s localhost:8001/demo/score -H "Content-Type: application/json" \
  -d '{"amount": 9, "category": "gas", "channel": "in store", "used_before": true}'
```

- `GET /health` says whether the model is loaded.
- `POST /demo/score` takes exactly four fields:
  - `amount`: $1 to $1,000.
  - `category`: `groceries`, `restaurants`, `gas`, `shopping`, `entertainment` or `travel`.
  - `channel`: `online` or `in store`.
  - `used_before`: whether the shopper has bought from this merchant before.

It returns `score`, `threshold`, `alert`, `not_enough_history`, `habit_rule_applied`, `large_purchase_rule_applied`, `reasons` and `alert_text`. Reasons are given for an alert, and when the habit rule stopped one. An alert can have a score below `threshold` when `large_purchase_rule_applied` is true. `alert_text` is the template, for alerts only.

The purchase is judged against six months of history of an invented shopper, in `demo_shopper.py`. The shopper was made up from scratch and is based on no real person's purchases. The history and purchase date are fixed, so the same choices always give the same score.

**Limits:** 10 scoring requests a minute per visitor, 60 a minute for everyone together, and 1 KB per request. Over the rate limit the answer is a 429 with a `Retry-After` header in seconds, which the demo site can read. `/health` and the browser's CORS preflight requests never count. The counts are in memory, so they reset when the server restarts.

**Privacy:** what visitors send is never logged or saved. Their addresses are held in memory only to count requests.

**CORS** lets browsers call it from the demo site, and from `localhost` and `127.0.0.1` on any port over http or https. It does not stop calls made outside a browser; the limits are for those.

## What visitors may find odd

These come from the model and its simulated training data, and the demo does not hide them:

- **In-store groceries alert from about $240**, even at the shopper's usual grocer. In the training data, all in-store grocery fraud is $237 to $398. See [Known limits of the training data](model.md#known-limits-of-the-training-data).
- **The model never flagged some categories** in a check of amounts from $20 to $1,000: travel and in-store shopping. Alerts there come from the large purchase rule.
- **Most limits of the large purchase rule start at $420**, even where [the table](alert-rules.md#alerts-on-unusually-large-purchases) says less, because the purchase must be twice the shopper's largest, $210. A new merchant with an unusual channel is the exception: $439 of gas bought online alerts, and so would $90.
- **`habit_rule_applied` is always false in practice.** The model no longer flags the shopper's small regular purchases, so the habit rule has nothing to stop.
- **Having used the merchant before barely changes the score**, and often raises it slightly. Its clearest effect is through the large purchase rule.
- **Online or in store changes the category only for groceries and shopping.** Elsewhere it picks which merchant the shopper used before, and can lower the large purchase rule's limit.
- **`not_enough_history` is always false**, because the shopper has a history.

## How it is deployed on Render

The demo API is already deployed. `render.yaml` describes the service: free plan (512 MB of memory, 0.1 CPU), Python 3.13.2, one worker. The server installs `requirements-demo.txt`, not `requirements.txt`. The model comes with the repository, so nothing is trained or downloaded there; see [adr/0002-commit-the-demo-model.md](adr/0002-commit-the-demo-model.md).

To set it up again from scratch:

1. Sign in to Render and choose **New > Blueprint**.
2. Connect this repository. Render reads `render.yaml`. Check that the plan says Free, then apply it. There are no secrets to enter.
3. Watch the build. It ends by scoring ten example purchases, and fails if any result differs from the Mac that trained the model.
4. Check the live service from your own machine:

   ```bash
   .venv/bin/python scripts/check_demo_scores.py --url https://YOUR-SERVICE.onrender.com
   ```

5. Check that visitors are told apart. Render does not document how it passes on their addresses. Send 11 scoring requests within a minute from one connection until you get a 429, then send one from another, such as a phone off Wi-Fi. If that also gets a 429, visitors share one limit and `visitor_of` in `demo_api.py` needs changing.
6. Point the demo site at the service's URL.

Merging to `main` does not update the live server. Later deploys are manual: **Manual Deploy** in the Render dashboard.

The free plan sleeps after 15 minutes without requests, and Render says waking takes about a minute. The demo site calls `/health` when it opens and shows that the server is waking up.

After retraining the model on purpose, update `MODEL_SHA256` in `demo_api.py`, run `scripts/check_demo_scores.py --save`, and commit both with the new model.
