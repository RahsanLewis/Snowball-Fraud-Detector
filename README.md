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
- `notebooks/05_retrain_without_unrealistic_patterns.ipynb`: finds the unrealistic patterns in the dataset, compares ways to remove their effect, and tests the model now in use.

Notebooks 02 to 04 describe the models before that retrain.

The notebooks only show results. The logic is in the `fraud_detector` package under `src/`, which `requirements.txt` installs in editable mode:

- `data.py`: download the dataset and load it as one timeline.
- `features.py`: base model features, personal layer features, and the checks that no history feature sees the present or the future.
- `training.py`: the time split and the XGBoost settings.
- `evaluation.py`: alert threshold for a precision floor, precision, recall and PR AUC.
- `patterns.py`: the dataset's unrealistic patterns, how much a model leans on them, and final alerts for the whole dataset.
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

It trains the date-only base model plus personal layer, saves the model, its alert threshold and its feature list to `models/base_personal_date_only_v2/`, and fails if the saved model's validation results differ from notebook 05's. It never opens the test file. The model is committed to git because the [public demo](#public-demo-api) runs on it, so a fresh clone already has it and retraining changes tracked files. The model before it is kept too: see [The model in use](#the-model-in-use). `score_plaid_transactions` in `scoring.py` then gives each card purchase a fraud score and an alert yes/no.

## The model in use

The previous model flagged a $9 gas purchase at a new station, because all gas fraud in the dataset is $6 to $25 and normal gas starts at $17. The model in use was retrained so that quirk, and similar ones, no longer decide the score:

- Cards that only ever commit fraud are left out of training.
- A higher amount can never lower the score, everything else equal.
- The threshold is chosen on validation without the two most unrealistic patterns: gas fraud, and cards that only commit fraud.

**It catches less fraud.** With all alert rules on:

| | Previous model | Model in use |
|---|---|---|
| **Test file (194 days)** | | |
| Precision | 83.8% | 83.6% |
| Recall | 61.4% | **47.2%** |
| False alerts per user | 0.280 | 0.219 |
| **Test file, without the two most unrealistic patterns** | | |
| Precision | 81.5% | 82.7% |
| Recall | 60.7% | **51.8%** |
| **Validation (80 days)** | | |
| Precision | 86.3% | 87.0% |
| Recall | 66.1% | **48.4%** |
| False alerts per user | 0.131 | 0.090 |
| **Validation without the two most unrealistic patterns** | | |
| Precision | 83.2% | 85.7% |
| Recall | 64.8% | **54.2%** |

- $9 of gas at a new station no longer alerts. $439 of gas bought online at a new merchant still does, through the [large purchase rule](#alerts-on-unusually-large-purchases).
- The test file was scored once, after the model and threshold were fixed.
- Neither model reaches 90% precision here. The threshold gives the model alone 90% on validation, and the large purchase rule then adds false alerts.

### Known limits of the training data

Leaving out two patterns does not make the rest true to life:

- **$300 in-store grocery purchases still alert.** About 94% of them do at a merchant new to the card, because all in-store grocery fraud in the dataset is $237 to $398. Leaving that fraud out of training as well cut recall on validation without the two most unrealistic patterns to 27%.
- **Small frauds are almost all missed.** On that same data the model in use catches 4% of frauds under $60 (previous model at a matching threshold: 22%). Real thieves do test cards with small charges.
- **Fraud in other categories also sits in narrow ranges**, such as $718 to $1,295 for online shopping.

The previous model is kept unmodified in `models/base_personal_date_only/`. [docs/adr/0003-retrain-without-unrealistic-patterns.md](docs/adr/0003-retrain-without-unrealistic-patterns.md) says why this fix was chosen and how to go back. Notebook 05 holds the evidence.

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

- **In-store groceries alert from about $240**, even at the shopper's usual grocer. In the training data, all in-store grocery fraud is $237 to $398. See [Known limits of the training data](#known-limits-of-the-training-data).
- **The model never flagged some categories** in a check of amounts from $20 to $1,000: travel and in-store shopping. Alerts there come from the large purchase rule.
- **Most limits of the large purchase rule start at $420**, even where the table says less, because the purchase must be twice the shopper's largest, $210. A new merchant with an unusual channel is the exception: $439 of gas bought online alerts, and so would $90.
- **`habit_rule_applied` is always false in practice.** The model no longer flags the shopper's small regular purchases, so the habit rule has nothing to stop.
- **Having used the merchant before barely changes the score**, and often raises it slightly. Its clearest effect is through the large purchase rule.
- **Online or in store changes the category only for groceries and shopping.** Elsewhere it picks which merchant the shopper used before, and can lower the large purchase rule's limit.
- **`not_enough_history` is always false**, because the shopper has a history.

### How it is deployed on Render

The demo API is already deployed. `render.yaml` describes the service: free plan (512 MB of memory, 0.1 CPU), Python 3.13.2, one worker. The server installs `requirements-demo.txt`, not `requirements.txt`. The model comes with the repository, so nothing is trained or downloaded there; see [docs/adr/0002-commit-the-demo-model.md](docs/adr/0002-commit-the-demo-model.md).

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

## Limits

The models were trained on card purchases, so the Plaid adapter passes on card purchases only.

### Tested on one person's real data

The automated tests use made-up transactions. The Plaid adapter, category mapping and the previous saved model have also been run on one person's real card data:

- **Before the first-day and habit rules below:** 5 alerts out of 217 purchases, all false.
- **After them:** 0 alerts out of 222 purchases.

This is one user with no known fraud. It shows fewer false alerts, not that the system catches real fraud, and the rules were designed after seeing those false alerts. The large purchase rule and the model now in use came later, and neither has a recorded result on this data.

### Spending bursts are mostly missed

In made-up tests of a burst of six purchases over two days, by 50 users with six months of history, scored with the previous model, four of the six never alerted. Every burst raised at least one alert, from its large grocery or online purchase. The first-day and habit rules below did not cause the misses: the model scored those purchases low.

### No alerts on a card's first day

A purchase on a card (a Plaid `account_id`) with no purchase on an earlier day is scored but never alerted on, and `/score` marks it `not_enough_history`. In the dataset, every fraud with no history is on a card that only ever commits fraud, which is a simulator artefact. The previous model learned from those cards that no history means fraud: with no rule, 58% of ordinary validation purchases would alert if they were a card's first (at notebook 05's threshold for it). They are now left out of training, and that falls to 0%. The rule is kept as a safeguard, because the dataset cannot show how real new cards behave.

- **Blind spot: real fraud on a card's first day gets no alert**, however high its score. This covers every purchase that day, and applies to each account separately, even if the user's other accounts have long histories. Skipped transactions do not count as history.
- **Sending only new transactions silences alerts.** History comes from the request alone, so a request without earlier purchases makes every account look new.
- **Cost on validation:** 3 frauds missed, all on fraud-only cards. No false alert is removed there, because the validation data has no normal card with an empty history.
- Results in notebooks 02 to 04 and in the saved models' details are measured without this rule or the two rules below. Notebook 05's are measured with all three.

### No alerts on a user's habits

The previous model flagged nearly every small gas station purchase, and a long record of buying lunch there did not lower the score. The model in use does not, so on validation this rule now stops 1 false alert and no correct one. It is kept as a safeguard for real cards. A purchase that would have alerted does not when:

- it is $100 or less,
- Plaid gave a `merchant_name`, and
- the user paid that same merchant on at least 3 earlier days, on any of their cards in the request, at amounts within 50% of this one.

Visits at other amounts, such as fuel at the same station, neither count nor cancel the habit. What this costs:

- **The first visits still alert**, until there are 3 earlier days. A purchase whose merchant Plaid did not name always can.
- **Blind spot: fraud repeated at one merchant goes quiet from the fourth day.** Earlier visits count even if they alerted, because the API is not told which purchases were confirmed as fraud.
- **Blind spot: a stolen card used where the user often shops, for a usual amount of $100 or less, gets no alert.** Broad names such as online marketplaces make this likelier.
- **Its cost may be understated.** The $100 limit was chosen after seeing validation results, each simulated user has one card so counting across cards is untested there, and simulated fraud does not imitate habits.

### Alerts on unusually large purchases

The model never lowers a score because the amount is higher, but it still ignores some odd combinations: $439 of gas bought online scores 0.15 for the demo shopper, well below the threshold of 0.48. So a purchase the model did not flag still alerts when all of these hold:

- it is at or above the limit for its category, merchant and channel, in the table below,
- it is at least twice the user's largest earlier purchase in that category; with none there, this check is skipped,
- it is at least twice the user's largest earlier purchase in any category; this check is skipped for a new merchant with an unusual channel, and
- the user's first purchase was at least 60 days before.

| Category | Usual channel | Merchant used before | New merchant | New merchant, unusual channel |
|---|---|---|---|---|
| Fuel | in store | $200 | $150 | $75 |
| Groceries | in store | $500 | $300 | $200 |
| Food and dining | in store | $400 | $250 | $150 |
| Personal care | in store | $400 | $250 | $150 |
| Health and fitness | in store | $600 | $400 | $250 |
| Entertainment | either | $500 | $300 | - |
| Kids and pets | either | $500 | $300 | - |
| Misc | either | $750 | $400 | - |
| Shopping | either | $1,000 | $500 | - |
| Home | either | $1,500 | $800 | - |
| Travel | online | $2,000 | $1,000 | $800 |

The limits are set in one place, `PURCHASE_LIMITS` in `scoring.py`.

- "Earlier" means on an earlier day, on any card in the request. The score is unchanged, and the first-day rule still wins.
- Online and in-store purchases of a category share one row and one largest purchase.
- Only purchases Plaid calls `TRANSPORTATION_GAS` are fuel. Parking, tolls, transit, taxis and car repairs use the Misc row, for limits and history.
- A merchant Plaid did not name is not treated as new, so the "used before" limit applies. A channel Plaid did not give is not treated as unusual.

**On Sparkov the rule only costs.** `scripts/measure_large_purchase_rule.py` compares it on validation (80 days, 908 normal users, 1,133 frauds) with the flat rule it replaced, which was $500 or more at a new merchant:

| | No rule | Flat $500 (before) | Per category (now) |
|---|---|---|---|
| Frauds caught | 548 | 548 | 548 |
| False alerts | 53 | 59 | 82 |
| Precision | 91.2% | 90.3% | 87.0% |
| Recall | 48.4% | 48.4% | 48.4% |
| False alerts per user | 0.058 | 0.065 | 0.090 |
| Added false alerts per user in the year after the wait | 0 | 0.33 | 0.44 |

- That is 23 more false alerts than the flat rule, 15 on travel and 8 on shopping, and no extra fraud caught.
- The last row covers each normal user's first year after the 60-day wait, partly on data the model was trained on.
- Without the check against any category, the rule would add more than twice as many false alerts, and 1.12 per user in that year (measured with the previous model). It was rejected for going over the agreed limit of 0.5.
- These results were seen before the rule was settled, so they are not an unbiased estimate.

**What Sparkov cannot test:**

- **Unusual channels.** It records a channel only for groceries, shopping and misc, and none of its purchases met the unusual channel limit. That limit, including the $439 gas case, is covered by unit tests only.
- **Fuel apart from other transport**, which are one category there. All of it was judged as fuel.
- **Missing merchant names, unknown channels and several cards per user.** It has none.
- **Whether real fraud is caught.** Its fraud amounts are simulated. The rule is a safety net for cases the dataset does not contain.

What it misses:

- **Most purchases by users who already made a large one.** One big purchase in any category, even an earlier fraud, raises the bar for good, so the lower limits matter mainly to users whose largest purchase is small. Only a new merchant with an unusual channel escapes this.
- **The first 60 days**, and the first day of any new card.

A merchant whose name changes looks new. First big travel bookings are the likeliest false alerts.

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
