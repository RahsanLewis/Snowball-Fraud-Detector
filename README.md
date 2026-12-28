# Snowball-Fraud-Detector
Real time fraud detection for Snowball users. An ML model trained on card transactions, a personal layer that learns each user's habits, and an LLM that explains every alert.

## See it in action

- [Try a purchase](https://snowball-demo-navy.vercel.app/demo/alerts/try-a-purchase): make up a purchase and the real model scores it live. It runs on Render's free plan, which can take about a minute to wake up.
- [Demo](https://snowball-demo-navy.vercel.app/demo): the Snowball app with made-up data. The alerts already in it are this detector's saved output, not a live run.
- [Snowball Debt Payoff](https://github.com/RahsanLewis/Snowball-Debt-Payoff): the app this detector is built for.

## Getting started

Requires Python 3.13.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_data.py
.venv/bin/jupyter lab notebooks/01_explore_dataset.ipynb
```

Notebooks:

- `notebooks/01_explore_dataset.ipynb`: exploration of the dataset.
- `notebooks/02_baseline_xgboost.ipynb`: baseline XGBoost base model on Plaid-available features, with and without hour of day.
- `notebooks/03_personal_layer.ipynb`: personal layer features from each cardholder's own history, compared with the base model.
- `notebooks/04_explanation_layer.ipynb`: explanation layer. Finds each alert's top reasons and has an LLM write a short alert from them.

The notebooks only show results. The logic is in the `fraud_detector` package under `src/`, which `requirements.txt` installs in editable mode:

- `data.py`: download the dataset and load it as one timeline.
- `features.py`: base model features, personal layer features, and the checks that no history feature sees the present or the future.
- `training.py`: the time split and the XGBoost settings.
- `evaluation.py`: alert threshold for a precision floor, precision, recall and PR AUC.
- `reasons.py`: top reasons as plain facts, and the template alert. No LLM.
- `explanations.py`: the LLM alert, its two checks and the fallback to the template.
- `plaid.py`: Plaid adapter. Turns Plaid transactions into the timeline the features read, and skips what is not a card purchase.
- `scoring.py`: save and load a trained model with its alert threshold and feature list, and score Plaid transactions.
- `api.py`: scoring API, a small FastAPI app that scores a user's Plaid transactions and explains the alerts.
- `demo_api.py`: public demo API, a separate app that scores one made-up purchase.
- `demo_shopper.py`: the demo's invented shopper and their purchase history.
- `plots.py`: charts shared by the notebooks.

Run the tests with `.venv/bin/python -m pytest`.

To save a model that can score Plaid transactions:

```bash
.venv/bin/python scripts/train_model.py
```

It trains the date-only base model plus personal layer as notebook 03 does, saves the model, its alert threshold and its feature list to `models/base_personal_date_only/`, and fails if the saved model's test results differ from notebook 03's. That one model is committed to git because the [public demo](#public-demo-api) runs on it, so a fresh clone already has it and retraining changes tracked files. `score_plaid_transactions` in `scoring.py` then gives each card purchase a fraud score and an alert yes/no.

## Scoring API

A small FastAPI app that scores one user's Plaid transactions with the saved model. It runs locally only: `/score` and `/explain` are not public. The only public API is the separate [demo](#public-demo-api).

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

`not_enough_history` is true when the account has no purchase on an earlier day in the request. The score is still returned, but `alert` is always false. See [No alerts on a card's first day](#no-alerts-on-a-cards-first-day).

`habit_rule_applied` is true when the purchase would have alerted but matches the user's habit at that merchant, so `alert` is false. The score is still returned. See [No alerts on a user's habits](#no-alerts-on-a-users-habits).

`large_purchase_rule_applied` is true when the model did not flag the purchase but the large purchase rule did, so `alert` is true with a score below the threshold. See [Alerts on unusually large purchases](#alerts-on-unusually-large-purchases).

Each transaction needs `transaction_id`, `account_id`, `amount` and `date`. The API also reads `authorized_date`, `merchant_name`, `name`, `payment_channel`, `personal_finance_category`, `pending` and `pending_transaction_id`, and ignores every other field. A badly formed request gets a 422 that says where the problem is without repeating what was sent. A request holds at most 20,000 transactions.

Transaction data is never logged or saved: it is held only while the request is answered. `/score` sends nothing to any other service. The API does not serve HTTPS itself, so put it behind something that does before sending it real data.

### Explaining alerts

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

`scripts/download_data.py` fetches the [Sparkov fraud dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) from Kaggle into `data/raw/` (about 500 MB, ignored by git). No Kaggle login was needed when this was written; if Kaggle asks for one, save an API token under `~/.kaggle/`.

Why this dataset: [docs/adr/0001-train-on-sparkov-dataset.md](docs/adr/0001-train-on-sparkov-dataset.md).

## Public demo API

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

### What visitors may find odd

These come from the model and its simulated training data, and the demo does not hide them:

- **A larger amount can score lower.** A $400 in-store grocery purchase scores 0.99 and a $1,000 one 0.06. At a new merchant the $1,000 one still alerts, through the [large purchase rule](#alerts-on-unusually-large-purchases). At the shopper's usual grocer it does not.
- **The model never flagged some categories** in a check of 12 amounts from $1 to $1,000: restaurants, travel and in-store shopping. Alerts there come from the large purchase rule.
- **Every purchase of $500 or more at a new merchant alerts**, because the shopper's largest purchase is $210.
- **Small gas station charges alert**, as described in [No alerts on a user's habits](#no-alerts-on-a-users-habits). At the shopper's usual station the habit rule stops most of them.
- **Having used the merchant before barely changes the score**, and often raises it slightly. Its clearest effects are through the habit rule and the large purchase rule.
- **Online or in store changes the category only for groceries and shopping.** Elsewhere it only picks which merchant the shopper used before.
- **`not_enough_history` is always false**, because the shopper has a history.

### How it is deployed on Render

The demo API is already deployed. `render.yaml` describes the service: free plan (512 MB of memory, 0.1 CPU), Python 3.13.2, one worker. The server installs `requirements-demo.txt`, not `requirements.txt`. The model comes with the repository, so nothing is trained or downloaded there; see [docs/adr/0002-commit-the-demo-model.md](docs/adr/0002-commit-the-demo-model.md).

To set it up again from scratch:

1. Sign in to Render and choose **New > Blueprint**.
2. Connect this repository. Render reads `render.yaml`. Check that the plan says Free, then apply it. There are no secrets to enter.
3. Watch the build. It ends by scoring nine example purchases, and fails if any result differs from the Mac that trained the model.
4. Check the live service from your own machine:

   ```bash
   .venv/bin/python scripts/check_demo_scores.py --url https://YOUR-SERVICE.onrender.com
   ```

5. Check that visitors are told apart. Render does not document how it passes on their addresses. Send 11 scoring requests within a minute from one connection until you get a 429, then send one from another, such as a phone off Wi-Fi. If that also gets a 429, visitors share one limit and `visitor_of` in `demo_api.py` needs changing.
6. Point the demo site at the service's URL.

Merging to `main` does not update the live server. Later deploys are manual: **Manual Deploy** in the Render dashboard.

The free plan sleeps after 15 minutes without requests, and Render says waking takes about a minute. The demo site calls `/health` when it opens and shows that the server is waking up.

After retraining the model on purpose, update `MODEL_SHA256` in `demo_api.py`, run `scripts/check_demo_scores.py --save`, and commit both with the new model.

## Limits

The models were trained on card purchases, so the Plaid adapter passes on card purchases only.

### Tested on one person's real data

The automated tests use made-up transactions. The Plaid adapter, category mapping and saved model have also been run on one person's real card data:

- **Before the first-day and habit rules below:** 5 alerts out of 217 purchases, all false.
- **After them:** 0 alerts out of 222 purchases.

This is one user with no known fraud. It shows fewer false alerts, not that the system catches real fraud, and the rules were designed after seeing those false alerts. The large purchase rule was added later and has not been run on this data.

### Spending bursts are mostly missed

In made-up tests of a burst of six purchases over two days, by 50 users with six months of history, four of the six never alerted. Every burst raised at least one alert, from its large grocery or online purchase. The first-day and habit rules below did not cause the misses: the model scored those purchases low.

### No alerts on a card's first day

A purchase on a card (a Plaid `account_id`) with no purchase on an earlier day is scored but never alerted on, and `/score` marks it `not_enough_history`. In the training data, every fraud with no history is on a card that only ever commits fraud, which is a simulator artefact. The model learned that no history means fraud, and scored ordinary first purchases high.

- **Blind spot: real fraud on a card's first day gets no alert**, however high its score. This covers every purchase that day, and applies to each account separately, even if the user's other accounts have long histories. Skipped transactions do not count as history.
- **Sending only new transactions silences alerts.** History comes from the request alone, so a request without earlier purchases makes every account look new.
- **Cost on validation:** recall falls from 71.5% to 66.3% and precision from 90.1% to 89.4%, at the same threshold. All 59 lost catches are on fraud-only cards. No false alert is removed there, because the validation data has no normal card with an empty history; the benefit is on real cards.
- The test results in the notebooks and in the saved model's details are measured without this rule or the two rules below.

### No alerts on a user's habits

The model flags nearly every small gas station purchase, because Sparkov has no normal ones under $17, and a long record of buying lunch there does not lower the score. So a purchase that would have alerted does not when:

- it is $100 or less,
- Plaid gave a `merchant_name`, and
- the user paid that same merchant on at least 3 earlier days, on any of their cards in the request, at amounts within 50% of this one.

Visits at other amounts, such as fuel at the same station, neither count nor cancel the habit. What this costs:

- **The first visits still alert**, until there are 3 earlier days. A purchase whose merchant Plaid did not name always can.
- **Blind spot: fraud repeated at one merchant goes quiet from the fourth day.** Earlier visits count even if they alerted, because the API is not told which purchases were confirmed as fraud.
- **Blind spot: a stolen card used where the user often shops, for a usual amount of $100 or less, gets no alert.** Broad names such as online marketplaces make this likelier.
- **Cost on validation**, on top of the first-day rule: 2 more frauds missed ($21 and $24) and 1 false alert removed. Recall falls from 66.3% to 66.1%; precision goes from 89.4% to 89.5%.
- **That cost may be understated.** The $100 limit was chosen after seeing these results, each simulated user has one card so counting across cards is untested there, and simulated fraud does not imitate habits. The gain is expected on real purchases, since the dataset has no small gas habits.

### Alerts on unusually large purchases

The model learned the amounts Sparkov's fraud uses, so amounts far above them score low. In-store grocery fraud runs from $237 to $398 in training: on validation purchases at new merchants, changing the amount to $400 alerted every time, and to $1,000 only 2% of the time. So a purchase the model did not flag still alerts when:

- it is at least $500,
- it is at least twice the user's largest purchase on any earlier day,
- Plaid gave a `merchant_name` the user has never paid on an earlier day, and
- the user's first purchase was at least 60 days before.

"The user" means every card in the request. The score is unchanged, and the first-day rule still wins.

**The benefit is unproven on Sparkov.** On validation the rule caught no extra fraud. It could hardly do so: the simulator's largest fraud is about $1,376, and no missed fraud of $500 or more on a normal card was above 1.34 times that user's largest purchase. The rule is a safety net for a case the dataset does not contain.

What it costs, by days of history required, measured without the test file:

| Wait | Extra fraud (validation) | Extra false alerts (validation) | Precision | Recall | Extra false alerts per normal user in the year after the wait |
|---|---|---|---|---|---|
| 30 days | 0 | 7 | 88.7% | 66.1% | 0.44 |
| **60 days (used)** | 0 | 7 | 88.7% | 66.1% | 0.33 |
| 90 days | 0 | 7 | 88.7% | 66.1% | 0.23 |

- Without the rule, precision is 89.5% and recall 66.1%. Validation cannot tell the waits apart, because its users already have long histories.
- **It about doubles false alerts for newer users.** The model alone gives 0.34 per user in that same year, partly on data it was trained on. The rate falls as history grows, to 0.04 a year on validation.
- Over the whole train file, the 60-day rule fired on 307 legitimate purchases and 2 frauds.
- Sixty days was chosen as a compromise: many banks give Plaid only about 90 days of transactions, so a longer wait could keep the rule silent for months. The limits were chosen after seeing these results, and counting across cards is untested because each simulated user has one.

What it misses:

- **Large purchases by users who already made one.** One big purchase, even an earlier fraud, raises the bar for good. Of made-up $3,000 purchases at new merchants, about half met the twice-the-largest condition; at $1,000 almost none did, because the typical simulated user's largest purchase is $1,795.
- **Purchases with no merchant name**, since the merchant cannot be called new.
- **The first 60 days**, and the first day of any new card.

A merchant whose name changes looks new, and a first purchase in a new category gets no special treatment: it is compared with the largest purchase in any category. First big travel bookings are the likeliest false alerts.

### Skipped transactions

Skipped transactions get no score and no alert, and are left out of the user's history:

- **Cash withdrawals and crypto purchases.** The training data has nothing like them, so a score would be a guess. Both are real fraud routes, and a user gets no alert on them.
- **Other transfers out**: wires, payment apps, moves to savings or investment accounts.
- **Loan and card payments**, including buy now, pay later instalments, which pay off an earlier purchase.
- **Rent.** It is large and expected, so it would mostly cause false alerts.
- **Bank fees.**
- **Money in**: income, deposits, transfers in, loan disbursements.
- **Refunds and credits**: any amount of zero or below.
- **Categories Plaid adds later** under a new top-level group, until the adapter is updated.
- **A pending transaction, once its posted transaction arrives.** The posted one is scored in its place.

### Weak category matches

Plaid's categories are mapped onto the 14 in the training data, and these have no close counterpart, so their scores deserve less trust:

- **Utilities** (electricity, internet, phone, water, waste) are treated as `home`.
- **Services and government** (insurance, legal, accounting, education, postage, storage, taxes, donations) are treated as `misc`, as are tobacco, Plaid's "other" category and transactions Plaid gave no category.
- **Superstores** are treated as `shopping`, though much of that spend is groceries.
- **Convenience stores** are treated as `grocery`.
- **Liquor stores and vending machines** are treated as `food_dining`.
- **Parking, tolls, transit, taxis, bike hire and car repairs** are treated as `gas_transport`, alongside fuel.
- **Music, TV and video game charges** are treated as `entertainment`, though most are online subscriptions.
- **Purchases with no usable payment channel** are treated as in store, except at online marketplaces.
