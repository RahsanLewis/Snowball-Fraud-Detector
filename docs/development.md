# Development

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

It trains the date-only base model plus personal layer, saves the model, its alert threshold and its feature list to `models/base_personal_date_only_v2/`, and fails if the saved model's validation results differ from notebook 05's. It never opens the test file. The model is committed to git because the [public demo](demo-api.md) runs on it, so a fresh clone already has it and retraining changes tracked files. The model before it is kept too: see [The model in use](model.md). `score_plaid_transactions` in `scoring.py` then gives each card purchase a fraud score and an alert yes/no.

## Dataset

`scripts/download_data.py` fetches the [Sparkov fraud dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) from Kaggle into `data/raw/` (about 500 MB, ignored by git). No Kaggle login was needed when this was written; if Kaggle asks for one, save an API token under `~/.kaggle/`.

Why this dataset: [adr/0001-train-on-sparkov-dataset.md](adr/0001-train-on-sparkov-dataset.md).
