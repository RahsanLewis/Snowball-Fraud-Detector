# Snowball Fraud Detector

Flags suspicious card purchases for users of [Snowball](https://github.com/RahsanLewis/Snowball-Debt-Payoff), a debt payoff app, and explains each alert in plain language.

**[Try it live](https://snowball-demo-navy.vercel.app/demo/alerts/try-a-purchase):** make up a purchase and the real model scores it. The free server can take about a minute to wake up. You can also browse [the full demo app](https://snowball-demo-navy.vercel.app/demo), which uses made-up data and saved alerts.

## Results

On 555,719 test transactions held out by date, with all alert rules on:

| Recall | Precision |
|---|---|
| **47.2%** of frauds caught | **83.6%** of alerts were fraud |

**The data is simulated**, so expect lower results on real purchases. Fraud is only 0.39% of the test data.

An earlier model caught 61.4%, partly by learning quirks of the simulation, such as flagging a $9 gas purchase. I retrained it to rely less on them and accepted the lower recall. [Why, and what it cost](docs/model.md).

## How it works

1. **Base model:** judges a purchase on its own details, such as amount, category and date. It uses only fields that Plaid, the bank data service, provides.
2. **Personal layer:** compares the purchase with the user's own history, such as usual amounts and recent spending. It is trained together with the base model as one XGBoost model.
3. **Explanation layer:** code turns the model's top reasons into plain facts, and Claude writes a short alert from them. Two checks reject invented figures or reasons, and a template takes over if either fails.

Three [alert rules](docs/alert-rules.md) run after the model. For example, a purchase far larger than the user's usual ones can alert even if the model missed it.

The public demo runs the model and the rules, but uses the template instead of Claude.

## Key limits

- **Small frauds are mostly missed.** In validation, the model caught about 4% of frauds under $60.
- **$300 in-store grocery purchases often alert.** About 94% do at a merchant new to the card, because of how the training data simulates grocery fraud.
- **Not proven on real fraud.** An earlier model ran on one person's real card data, which had no known fraud.
- **No alerts on a card's first day.** Without earlier purchases there is nothing to compare against.
- **Only the demo is public.** The API that scores a full Plaid history runs locally.

## Quick start

Requires Python 3.13. The trained model is included, so you don't need the dataset or an API key.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn fraud_detector.demo_api:create_demo_app --factory --port 8001
```

Then, in another terminal, score $439 of gas bought online:

```bash
curl -s localhost:8001/demo/score -H "Content-Type: application/json" \
  -d '{"amount": 439, "category": "gas", "channel": "online", "used_before": false}'
```

Run the tests with `.venv/bin/python -m pytest`.

## Details

- [Model](docs/model.md): full results, the retrain and what the training data gets wrong
- [Alert rules](docs/alert-rules.md): when each applies and what it misses
- [Plaid transactions](docs/plaid.md): what is skipped and weak category matches
- [Scoring API](docs/api.md): scoring, explanations and privacy
- [Public demo API](docs/demo-api.md): limits, quirks and deployment
- [Development](docs/development.md): notebooks, code layout, dataset and training
- [Decision records](docs/adr) and [glossary](GLOSSARY.md)
