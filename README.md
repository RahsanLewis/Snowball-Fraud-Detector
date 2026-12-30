# Machine Learning Fraud Detector

Flags suspicious card purchases for users of [Snowball](https://github.com/RahsanLewis/Snowball-Debt-Payoff), a debt payoff app, and explains each alert in plain language.

**[Try it live](https://snowball-demo-navy.vercel.app/demo/alerts/try-a-purchase):** make up a purchase and the real model scores it. The free server can take about a minute to wake up. You can also browse [the full demo app](https://snowball-demo-navy.vercel.app/demo), which uses made-up data and saved alerts.

## Results

The best benchmark model isn't the one in the demo. Here is why. The test data is **simulated**, so expect lower results on real purchases.

1. **Best case:** knowing each purchase's time, the benchmark caught **92.3%** of fraud, and 85.3% of its alerts were fraud (precision).
2. **Plaid, the bank data service, often gives no time.** The version for real use drops it: **65.1%** caught.
3. **Simulated fraud has unrealistic patterns.** On one person's real card data, that version raised 5 alerts, all false. I traced them to patterns such as small gas purchases nearly always being fraud.
4. **To stop those false alerts,** I added alert rules, which cut the 5 to 0. Retraining to rely less on the patterns cut false alerts per user in testing from **0.280 to 0.219**.
5. **Fewer false alarms cost recall.** The deployed demo model catches **47.2%** of fraud at **83.6%** precision, down from 61.4% before retraining with the same rules. This was a deliberate trade.

Sources: [notebook 03](notebooks/03_personal_layer.ipynb), [model details](docs/model.md).

## How it works

1. **Base model:** judges a purchase on its own details, such as amount, category and date. It uses only fields that Plaid provides.
2. **Personal layer:** compares the purchase with the user's own history, such as usual amounts and recent spending. It is trained together with the base model as one XGBoost model.
3. **Explanation layer:** code turns the model's top reasons into plain facts, and Claude writes a short alert from them. Two checks reject invented figures or reasons, and a template takes over if either fails.

Three [alert rules](docs/alert-rules.md) run after the model. For example, an unusually large purchase can alert even if the model missed it.

The public demo runs the model and the rules, but uses the template instead of Claude.

## Key limits

- **Small frauds are mostly missed.** In validation, the model caught about 4% of frauds under $60.
- **$300 in-store grocery purchases often alert.** About 94% do at a merchant new to the card, because of how grocery fraud is simulated.
- **Not proven on real fraud.** The real card data had no known fraud, and the retrained model has no recorded result on it.
- **No alerts on a card's first day.** There is nothing to compare against.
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
