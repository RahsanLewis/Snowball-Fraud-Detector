# Snowball Fraud Detector

## Goal

Real-time fraud detection for users of the Snowball debt app. Three parts are planned:

1. **Base model**: an XGBoost model trained on a public card fraud dataset, shared by all users.
2. **Personal layer**: learns each user's own habits from their Plaid transactions.
3. **LLM explanations**: explains every alert in plain language.

Only the base model has been started. Terms are defined in [GLOSSARY.md](GLOSSARY.md); use them as written there.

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
- **The base model is transaction-only.** Anything that depends on a cardholder's history belongs to the personal layer.
- **Hour of day is treated as optional.** Plaid returns a transaction time only for some banks, so every base model result is reported both with hour and date-only.
- **Evaluate with precision, recall and PR AUC**, never accuracy. Report recall at a 90% precision floor, with the threshold chosen on validation, alongside the full precision-recall curve.
- **Split by time, never at random.** First 85% of the train file trains, the last 15% validates, the test file is scored once.
- **Data stays out of git.** `data/` is ignored; the download script reproduces it.
- **Notebooks are committed with outputs** and must run end to end.
- **Dependencies** are pinned in `requirements.txt` and installed with pip into `.venv` (Python 3.13).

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

From `notebooks/01_explore_dataset.ipynb`: 84.6% of fraud falls between 22:00 and 03:59, and median fraud is $390 against $47 for legitimate transactions.

## Open questions

- Serve two base models (with and without hour) or one that tolerates a missing hour?
- How to keep precision stable as the fraud rate drifts.
- The mapping from Plaid's `personal_finance_category` onto the dataset's 14 categories has not been built.
- No model file is saved yet; the notebooks only measure.

## Layout

```text
data/raw/      downloaded CSVs (ignored)
docs/adr/      decision records
notebooks/     01 exploration, 02 baseline model
scripts/       download_data.py
```
