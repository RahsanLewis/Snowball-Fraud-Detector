# Machine Learning Fraud Detector

## Goal

Fraud detection for users of the Snowball debt app. Three parts are planned:

1. **Base model**: an XGBoost model trained on a public card fraud dataset, shared by all users.
2. **Personal layer**: learns each user's own habits from their Plaid transactions.
3. **LLM explanations**: explains every alert in plain language.

The base model and a first personal layer have been measured in notebooks, and a first explanation layer is built. A Plaid adapter, a saved date-only model and a small API can score a user's Plaid transactions and explain the alerts; the API runs locally only and is not deployed, so `/score` and `/explain` are not public. A separate public demo API scores one made-up purchase; it is deployed on Render's free plan and used by the demo site's [Try a purchase](https://snowball-demo-navy.vercel.app/demo/alerts/try-a-purchase) page. The demo site's other alerts are saved output. All logic lives in the `fraud_detector` package under `src/`; the notebooks import it and show results. Terms are defined in [GLOSSARY.md](GLOSSARY.md); use them as written there.

## Dataset

Sparkov simulated credit card transactions, `kartik2112/fraud-detection` on Kaggle.

- Fetch with `.venv/bin/python scripts/download_data.py`. Files land in `data/raw/` (`fraudTrain.csv`, `fraudTest.csv`, about 500 MB) and are ignored by git.
- 1,852,394 transactions, 999 cardholders, 693 merchants, January 2019 to December 2020. No missing values or duplicates.
- Fraud is 0.52% of transactions (0.58% in the train file, 0.39% in the test file).
- The two files are split by time at 2020-06-21.

Known quirks:

- The data is simulated and its fraud patterns are very clean. Scores overstate real-world performance.
- 908 of 999 cardholders appear in both files.
- Every merchant name has a `fraud_` prefix. It is a generator artefact, not a label.
- `unix_time` disagrees with `trans_date_trans_time`. Use `trans_date_trans_time`.
- Cardholder-to-merchant distance carries no fraud signal.

## Decisions

- **Train on Sparkov, not ULB or IEEE-CIS.** Its columns are readable and map to Plaid fields. See [docs/adr/0001-train-on-sparkov-dataset.md](docs/adr/0001-train-on-sparkov-dataset.md).
- **The base model uses only Plaid-available features.** Currently: amount, category, payment channel, day of week, weekend flag, day of month, and optionally hour of day. Demographics, merchant names, locations and identifiers are excluded.
- **Plaid categories map to the dataset's 14 by `personal_finance_category.detailed`.** The spending codes are the same in Plaid's v1 and v2 taxonomies, so one lookup serves both. Plaid's `payment_channel` picks between `_net` and `_pos`; channel `other` defaults to `_pos`, except online marketplaces, which go to `_net`.
- **The model's payment channel is read off the mapped category, never passed through from Plaid.** Training only saw "unspecified" for the ten categories without a `_net` / `_pos` suffix.
- **Transactions that are not card purchases are skipped**: neither scored nor added to history. That covers income, transfers in and out (including cash withdrawals and crypto), loan disbursements, loan payments (including card payments and buy now, pay later instalments), bank fees, rent, and refunds (amount of zero or below). Rent is large and expected, so it would mostly cause false alerts. Withdrawals and crypto are a known gap, listed in [docs/plaid.md](docs/plaid.md).
- **A detailed category Plaid adds later follows its primary category; a new primary category is skipped** as "unrecognised category", so a change to Plaid's list shows up in the skipped transactions. A transaction with no category goes to `misc`.
- **The Plaid adapter dates a transaction by `authorized_date`, falling back to `date`,** and names the merchant by `merchant_name`, falling back to `name`. `account_id` stands in for the card number. `transaction_id` is carried through. Its timeline has no time of day, so history is built on the "to the day" clock.
- **A pending transaction is dropped when a posted one's `pending_transaction_id` points to it.** Plaid gives the two different ids, and keeping both would count one purchase twice in history.
- **One purchase alerts the user once, and the Snowball app makes sure of it, not this API.** The API stores nothing, so `/score` can flag a pending charge and later its posted replacement, often at a different amount. The app saves the alerts: when a charge posts, it uses `pending_transaction_id` to move the existing alert to the new id and keeps the user's answer (`recordAlerts` in `src/lib/fraud-alerts.ts` of Snowball-Debt-Payoff).
  - Known gap: if Plaid sends the posted charge without that link, the user can get a second alert.
- **The saved model is the date-only base + personal model**, since Plaid always gives a date. `scripts/train_model.py` trains it and saves the model, its alert threshold and its feature list to `models/base_personal_date_only_v2/`. The script loads the saved model back and fails unless its validation results equal notebook 05's; when the notebook's numbers change, update the ones in the script. It never opens the test file.
- **The saved model is trained without the two most unrealistic patterns.** Fraud-only cards are left out of training, a higher amount can never lower the score (`higher_amount_never_safer` in `train_model`), and early stopping and the threshold use validation without gas fraud and fraud-only cards. See [docs/adr/0003-retrain-without-unrealistic-patterns.md](docs/adr/0003-retrain-without-unrealistic-patterns.md), which also says how to go back. The code is in `patterns.py`.
  - $9 of gas at a new station must not alert; $439 of online gas at a new merchant must. Tests check both, also through `/demo/score`.
  - Say "without the two most unrealistic patterns", never "realistic": other patterns remain.
- **Saved models stay out of git, except the one in use and the one before it.** `models/base_personal_date_only_v2/` and `models/base_personal_date_only/` are committed; the rest of `models/` is ignored. See [docs/adr/0002-commit-the-demo-model.md](docs/adr/0002-commit-the-demo-model.md). After retraining on purpose, commit the new model together with `MODEL_SHA256` in `demo_api.py` and the output of `scripts/check_demo_scores.py --save`.
- **Scoring takes a user's whole Plaid history, not only the new transactions.** History features are rebuilt from it on every call.
- **No alert without history.** A purchase on a card (`account_id`) with no purchase on an earlier day keeps its score but is never an alert, and `/score` marks it `not_enough_history`. The rule is in `score_timeline`, outside the model; the model and threshold are unchanged. The previous model learned "no history means fraud" from the fraud-only cards: all 390 zero-history frauds in the train file are on them. The model in use is trained without them, so the rule is now a safeguard for real cards, kept by the user's choice.
  - Cost on validation: 3 more frauds missed, all on fraud-only cards. No false alert is removed there.
  - Blind spot: real fraud on an account's first day gets no alert. A caller that sends only new transactions gets none at all.
  - Results in notebooks 02 to 04, and in the saved models' details, are measured without this rule, the habit rule or the large purchase rule. Notebook 05's use all three.
- **Habit rule: no alert on a purchase the user makes habitually.** It applies at $100 or less, when the user paid the same Plaid `merchant_name` on at least 3 earlier days, on any card in the request, at amounts within 50% of this one. Other amounts neither count nor cancel the habit. `/score` sets `habit_rule_applied` only when the rule stopped an alert. It is `matches_habit` in `scoring.py`, applied by `score_plaid_transactions` after the no-history rule.
  - It never applies without `merchant_name`. The timeline carries that name separately from `merchant`, which falls back to the raw description.
  - With the model in use it stops 1 false alert on validation and no correct one. Kept by the user's choice, for real cards. The $100 limit was chosen after seeing validation.
  - Blind spots: fraud repeated at one merchant goes quiet from the fourth day, since alerted visits count, and so does a stolen card used at the user's usual merchants for usual amounts.
- **Large purchase rule: alert when a purchase reaches its category's limit and is far larger than the user's earlier ones,** even if the score is low. The limits are in one table, `PURCHASE_LIMITS` in `scoring.py`: per category, for a merchant used before, a new merchant, and a new merchant with an unusual channel. It also needs at least 2x the user's largest earlier purchase in that category (skipped if there is none), at least 2x their largest in any category (skipped for a new merchant with an unusual channel), and 60 days since the user's first purchase, all across every card in the request. It is `judge_large_purchases` in `scoring.py`, applied last. `large_purchase_rule_applied` is set only when the rule, not the model, raised the alert. It never overrides `not_enough_history`.
  - Only `TRANSPORTATION_GAS` gets the gas limits. Parking, tolls, transit, taxis and car repairs use the misc row, for limits and history. The adapter's `limit_category` and `channel` columns carry this; neither is a model input.
  - No merchant name: not new, so the "used before" limit applies. Unknown channel: not unusual.
  - Why: the model ignores odd combinations such as $439 of gas bought online.
  - **The benefit is unproven on Sparkov.** On validation it catches 0 more frauds. Against no rule it adds 29 false alerts (precision 91.2% to 87.0%); against the flat $500 rule it replaced, 23. `scripts/measure_large_purchase_rule.py` reproduces this. No Sparkov purchase met an unusual channel limit, so that part rests on unit tests.
  - In the year after the wait it adds 0.44 false alerts per user. The user's condition is no more than 0.5: without the any-category check it would be 1.12 (measured with the previous model). The 60-day wait was also the user's choice.
  - Its reasons are its own facts (`large_purchase_reasons`), never SHAP values, and say "on the cards we checked". They call a merchant new or a channel unusual only where the rule treated it so. `/explain` always uses the template for it, because the LLM prompts say a model flagged the purchase.
  - Blind spot: one past large purchase raises the bar for good, except at a new merchant with an unusual channel.
- **The scoring API is a FastAPI app built by `create_app`** in `api.py`, run with `uvicorn fraud_detector.api:create_app --factory`. `POST /score` returns each purchase's score, alert, `not_enough_history`, `habit_rule_applied` and `large_purchase_rule_applied` plus the skipped transactions with reasons; `GET /health` says whether the model is loaded. The model is loaded once at startup. `POST /explain` is described below.
- **`/score` and `/explain` require the secret key in `FRAUD_API_KEY`, sent in the `X-API-Key` header.** The app refuses to start if the key is unset or still the `.env.example` placeholder, or if no model is saved. `.env` stays out of git.
- **The API never logs or saves transaction data.** Validation errors say where the problem is without repeating the value sent, and a failure is logged by its exception type only. That includes alert text. `create_app` holds the `anthropic` logger at WARNING, because at debug level the SDK logs whole requests. `tests/test_api.py` checks this; keep it passing.
- **`/score` never calls the LLM.** It returns scores and alerts, no reasons or alert text.
- **`POST /explain` connects the explanation layer.** It takes the full history plus 1 to 5 `transaction_ids`, scores again with `score_plaid_transactions`, and returns each id's status: `explained`, `not_an_alert`, `skipped` or `not_found`. Only `explained` causes LLM requests, and not when the large purchase rule raised the alert. The logic is `explain_plaid_transactions` in `explanations.py`.
  - More than 5 ids is a 422 before any scoring.
  - Alerts are written in parallel within 30 seconds in total (`LLM_SECONDS`), with no SDK retries. Once time is up, no new LLM request starts, so an alert still being written is never sent for review. Late alerts, any LLM failure and missing credentials all give the template.
  - The response says `llm` or `template` but not why, because the reason can quote rejected text.
- **The public demo is a separate app**, `create_demo_app` in `demo_api.py`, with only `GET /health` and `POST /demo/score`. It must never import `anthropic`, `api.py` or `explanations.py`, need a secret, take free text, log what visitors send, or call a purchase fraud. `tests/test_demo_api.py` checks this; keep it passing.
  - It scores with `score_plaid_transactions`, so the model and all three alert rules are the real ones. Reasons are returned for alerts and when the habit rule stopped one; the template text for alerts only.
  - The shopper in `demo_shopper.py` is invented from scratch. Never base it on real purchases. Changing it changes the scores, so run `scripts/check_demo_scores.py --save` afterwards.
  - Limits: $1 to $1,000, 1 KB, 10 requests a minute per visitor and 60 in all, counted in memory by one worker. `/health` and CORS preflights never count. A 429 carries `Retry-After`, exposed through CORS.
  - `requirements-demo.txt` is the server's package list. Keep its versions equal to `requirements.txt`; a test compares them.
  - Merging to `main` does not update the live server: deploys are started by hand in the Render dashboard.
  - Render's build runs `scripts/check_demo_scores.py` and fails if the server's scores differ from the Mac's.
- **Facts about the model's history say "on this card".** History is kept per `account_id`, and a user may have other cards, so "You have not paid this merchant before" can be false. Both prompts require the words, and the reason check must reject an alert that drops them.
- **The adapter's automated tests use made-up transactions only.** They are in `tests/test_plaid.py`, which also holds Plaid's full v2 category list. Keep it passing, and update the list when Plaid's changes.
- **The base model is transaction-only.** Anything that depends on a cardholder's history belongs to the personal layer.
- **Hour of day is treated as optional.** Plaid returns a transaction time only for some banks, so every base model result is reported both with hour and date-only.
- **Personal layer features look only at strictly earlier transactions by the same cardholder.** They never read `is_fraud`. `cc_num` and `merchant` are used to group history, never as model inputs.
- **Date-only personal layer features use earlier calendar days only.** Without a time of day the order of same-day transactions is unknown, so they are ignored.
- **Every history feature is checked against a slow rebuild and a cut-off timeline.** The checks are in `features.py`; notebook 03 runs them on the dataset and `tests/test_pipeline.py` on a small made-up timeline. Keep both passing when features change.
- **History runs across the train and test files as one timeline.** A cardholder's past carries over; labels do not.
- **Reasons come from SHAP values and are written as facts by code.** Only features that pushed the score towards fraud count. The large purchase rule gives its own facts instead. The LLM sees those sentences and a one-line transaction summary: no feature names, SHAP values, card numbers, merchant names or labels.
- **Every LLM alert passes two checks before use.** Each figure in it must appear in the facts it was given (code), and each reason it gives must be one of those facts (a second LLM request that reviews the alert against the facts list). If either check fails or cannot run, the template alert built from the same facts is used. Keep `tests/test_explanations.py` passing.
- **The reason check is itself tested with planted reasons** in notebook 04, including listed reasons with "on this card" removed. Keep that test when the prompts change.
- **The explanation layer uses Claude Opus 5.6** (`claude-opus-5-6`) through the Anthropic SDK, at low effort.
- **Evaluate with precision, recall and PR AUC**, never accuracy. Report recall at a 90% precision floor, with the threshold chosen on validation, alongside the full precision-recall curve.
- **Split by time, never at random.** First 85% of the train file trains, the last 15% validates, the test file is scored once, after everything is fixed.
- **README.md stays under 600 words** (`wc -w README.md`), written for a recruiter with 30 seconds. Details go in the matching file under `docs/`, linked from the README. When results or limits change, update both.
- **Data stays out of git.** `data/` is ignored; the download script reproduces it.
- **Logic lives in `src/fraud_detector`, not in notebooks.** A notebook loads, calls the package and shows results; a function a second notebook would need goes in the package. Notebook 01's exploration tables and charts are the exception.
- **Notebooks are committed with outputs** and must run end to end.
- **Dependencies** are pinned in `requirements.txt` and installed with pip into `.venv` (Python 3.13). The same file installs the package itself in editable mode (`-e .`), which is how notebooks, scripts and tests import it.

## Results so far

Baseline XGBoost, untuned, scored on the test file (555,719 transactions, 2,145 fraud). From `notebooks/02_baseline_xgboost.ipynb`.

| Model | PR AUC | Precision | Recall |
|---|---|---|---|
| With hour of day | 0.783 | 85.2% | 60.3% |
| Date only | 0.648 | 85.1% | 32.6% |

Precision and recall are at the threshold tuned for 90% precision on validation. Random flagging would score a PR AUC of 0.004.

- Losing the time of day roughly halves recall.
- The 90% precision floor was not met on the test file; both models landed near 85%. Fraud is rarer in the test period, which is the likely cause.
- Amount and category carry the date-only model. Calendar features contribute about 1% of gain each.

The model in use against the previous one, final alerts with all three rules. From `notebooks/05_retrain_without_unrealistic_patterns.ipynb`.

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

- The retrain costs recall on every version of the data. On the original test file precision does not improve either; the gain is fewer false alerts and no alerts on small gas purchases.
- The category limits are still needed: $439 of online gas scores 0.15 and alerts only through them. On validation they catch no extra fraud and add 29 false alerts.

Base model plus personal layer, same settings, split and threshold rule. The date-only one is the previous saved model. From `notebooks/03_personal_layer.ipynb`.

| Model | PR AUC | Precision | Recall |
|---|---|---|---|
| Base + personal, with hour | 0.958 | 85.3% | 92.3% |
| Base + personal, date only | 0.822 | 89.0% | 65.1% |

- History about doubles date-only recall (32.6% to 65.1%). Neither model meets the 90% floor on test: date only lands at 89.0%, with hour at 85.3%.
- Recent spend (previous day, previous 7 days, against the cardholder's usual daily spend) does most of the work. Usual-amount features mainly cut false alerts. A new merchant is a weak signal.
- 91 of 999 cards only ever commit fraud and have no legitimate history (16 cards, 163 frauds in the test file). The personal layer catches nearly all of them, which is a simulator artefact. Excluding them, date-only recall goes from 33.1% to 62.9% at 87.8% precision.
- The personal layer is one XGBoost model trained on base and history features together, not yet a separate layer on a saved base model.

Explanation layer, on the same test alerts (1,570 date only, 2,320 with hour). From `notebooks/04_explanation_layer.ipynb`.

- SHAP contributions add up to the model's raw score for every alert.
- The amount is among the top reasons in 97% of date-only alerts and the strongest in 60%. Recent spend against usual daily spend appears in 69%. With a time of day, the hour is a reason in 63% of alerts. A new merchant or category is almost never a top reason.
- All 20 sampled alerts (10 per model) were written by the LLM and passed both checks; none fell back to the template. 20 is too few to give a fallback rate.
- The reason check caught 20 of 20 planted reasons (an invented reason inserted into each passing alert) and flagged nothing else in those alerts. Subtler slips, such as one strengthened word, are untested.
- It also caught 20 of 20 listed facts planted with "on this card" removed, ten of them "You have not paid this merchant before.", and flagged nothing else.
- `/explain` with five alerts took about 3 seconds in three live runs on made-up transactions, all 15 written by the LLM. The limit is 30 seconds.
- Each alert takes two LLM requests: one to write it, one to review it.
- When amount or category is the strongest reason, the alert can only say so ("the main reasons were the amount and that it was an in-store grocery charge"), which tells the user little.

Real Plaid data, one person's cards, previous saved model: 5 alerts out of 217 purchases, all false; after the no-history and habit rules, 0 alerts out of 222. This is one user with no known fraud, and the rules were designed after seeing those alerts. It shows fewer false alerts, not that real fraud is caught. Neither the large purchase rule nor the model in use has a recorded result on it. Never put merchants or amounts from real data in the repo.

Made-up spending bursts, previous model (six purchases over two days, 50 users with six months of history): four of the six purchases never alerted, with or without the no-history and habit rules. Every burst raised at least one alert, from its large grocery or online purchase.

From `notebooks/01_explore_dataset.ipynb`: 84.6% of fraud falls between 22:00 and 03:59, and median fraud is $390 against $47 for legitimate transactions.

## Open questions

- Whether the large purchase rule catches real fraud, and how often it fires on real users.
- Serve two base models (with and without hour) or one that tolerates a missing hour?
- How to keep precision stable as the fraud rate drifts.
- The Plaid category mapping has been run on one person's real data only, with no known fraud. Its weak matches are listed in [docs/plaid.md](docs/plaid.md); how well they score is unknown.
- How to catch a burst of spending. The model misses most purchases in a made-up two-day burst.
- The Plaid adapter ignores `authorized_datetime`, so the with-hour models cannot be fed from Plaid yet.
- Scoring rebuilds a user's whole history on every call. Fine for one user; untested at volume.
- How to catch fraud on a card's first day. The no-history rule stays silent there, and the dataset has no fraud on a normal card's first day to learn from.
- In-store grocery purchases of about $240 and up still alert, because all in-store grocery fraud in the dataset is $237 to $398. Leaving that fraud out cuts recall to 27%. About 94% of $300 purchases at a merchant new to the card alert.
- How to catch small test charges. The model in use catches 4% of validation frauds under $60.
- Whether the no-history and habit rules can go, once the model in use has been tried on real cards.
- Whether same-day history can be used for date-only banks, given the order Plaid delivers transactions in.
- Whether confirmed fraud should be removed from a user's history.
- Only the date-only model is saved. The with-hour models are measured in notebooks only.
- Whether Render passes on visitors' addresses in a way that cannot be faked. If not, only the demo's overall limit holds.
- Where the main API will be deployed, and what will serve HTTPS in front of it. It has one shared key, no rate limit and no per-user access control.
- The API is stateless: the caller sends a user's full history on every request. Whether it should keep history itself is undecided.
- Should alerts name the merchant? It is not a model input and is not sent to the LLM today.
- Is Opus needed for a few sentences per alert, or would a smaller model pass the check as often?

## Layout

```text
data/raw/        downloaded CSVs (ignored)
docs/            details moved out of the README: model, alert rules, Plaid, both APIs, development
docs/adr/        decision records
src/fraud_detector/
  data.py          download, load one file, load both as one timeline
  features.py      base model features, personal layer features and their two checks
  training.py      time split, Dataset, XGBoost settings
  evaluation.py    threshold for a precision floor, result rows, fraud-only cards, ablation
  patterns.py      unrealistic patterns, how much a model leans on them, final alerts on the dataset
  reasons.py       top reasons as facts, and the template alert; never imports the LLM package
  explanations.py  alert prompt, checks, Plaid alerts for the API, planted-reason tests
  plaid.py         Plaid adapter: category mapping, skipped transactions, timeline
  scoring.py       save and load a model with its threshold and features, score Plaid transactions
  api.py           scoring API: POST /score, POST /explain, GET /health
  demo_api.py      public demo API: POST /demo/score, GET /health
  demo_shopper.py  the demo's invented shopper and history
  plots.py         precision-recall, confusion matrix and gain charts
notebooks/       01 exploration, 02 baseline model, 03 personal layer, 04 explanation layer, 05 retrain
models/          saved models (ignored, except base_personal_date_only_v2, in use, and base_personal_date_only, before it)
scripts/         download_data.py, train_model.py, check_demo_scores.py, measure_large_purchase_rule.py
render.yaml      Render setup for the demo; installs requirements-demo.txt
tests/           run with .venv/bin/python -m pytest
```
