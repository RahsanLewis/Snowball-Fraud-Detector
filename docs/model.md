# The model in use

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

- $9 of gas at a new station no longer alerts. $439 of gas bought online at a new merchant still does, through the [large purchase rule](alert-rules.md#alerts-on-unusually-large-purchases).
- The test file was scored once, after the model and threshold were fixed.
- Neither model reaches 90% precision here. The threshold gives the model alone 90% on validation, and the large purchase rule then adds false alerts.

## Known limits of the training data

Leaving out two patterns does not make the rest true to life:

- **$300 in-store grocery purchases still alert.** About 94% of them do at a merchant new to the card, because all in-store grocery fraud in the dataset is $237 to $398. Leaving that fraud out of training as well cut recall on validation without the two most unrealistic patterns to 27%.
- **Small frauds are almost all missed.** On that same data the model in use catches 4% of frauds under $60 (previous model at a matching threshold: 22%). Real thieves do test cards with small charges.
- **Fraud in other categories also sits in narrow ranges**, such as $718 to $1,295 for online shopping.

The previous model is kept unmodified in `models/base_personal_date_only/`. [adr/0003-retrain-without-unrealistic-patterns.md](adr/0003-retrain-without-unrealistic-patterns.md) says why this fix was chosen and how to go back. Notebook 05 holds the evidence.

## Tests beyond the dataset

## Tested on one person's real data

The automated tests use made-up transactions. The Plaid adapter, category mapping and the previous saved model have also been run on one person's real card data:

- **Before the [first-day and habit rules](alert-rules.md):** 5 alerts out of 217 purchases, all false.
- **After them:** 0 alerts out of 222 purchases.

This is one user with no known fraud. It shows fewer false alerts, not that the system catches real fraud, and the rules were designed after seeing those false alerts. The large purchase rule and the model now in use came later, and neither has a recorded result on this data.

## Spending bursts are mostly missed

In made-up tests of a burst of six purchases over two days, by 50 users with six months of history, scored with the previous model, four of the six never alerted. Every burst raised at least one alert, from its large grocery or online purchase. The [first-day and habit rules](alert-rules.md) did not cause the misses: the model scored those purchases low.
