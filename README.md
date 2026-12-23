# Snowball-Fraud-Detector
Real time fraud detection for Snowball users. An ML model trained on card transactions, a personal layer that learns each user's habits, and an LLM that explains every alert.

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

`scripts/download_data.py` fetches the [Sparkov fraud dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) from Kaggle into `data/raw/` (about 500 MB, ignored by git). No Kaggle login was needed when this was written; if Kaggle asks for one, save an API token under `~/.kaggle/`.

Why this dataset: [docs/adr/0001-train-on-sparkov-dataset.md](docs/adr/0001-train-on-sparkov-dataset.md).
