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
- `notebooks/04_explanation_layer.ipynb`: explanation layer. Finds each alert's top reasons and has an LLM write a short alert from them.

The notebooks only show results. The logic is in the `fraud_detector` package under `src/`, which `requirements.txt` installs in editable mode:

- `data.py`: download the dataset and load it as one timeline.
- `features.py`: base model features, personal layer features, and the checks that no history feature sees the present or the future.
- `training.py`: the time split and the XGBoost settings.
- `evaluation.py`: alert threshold for a precision floor, precision, recall and PR AUC.
- `explanations.py`: top reasons, the LLM alert, its two checks and the template fallback.
- `plots.py`: charts shared by the notebooks.

Run the tests with `.venv/bin/python -m pytest`.

Notebook 04 calls the Claude API to write alerts. Sign in first, or it falls back to template alerts:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

`scripts/download_data.py` fetches the [Sparkov fraud dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) from Kaggle into `data/raw/` (about 500 MB, ignored by git). No Kaggle login was needed when this was written; if Kaggle asks for one, save an API token under `~/.kaggle/`.

Why this dataset: [docs/adr/0001-train-on-sparkov-dataset.md](docs/adr/0001-train-on-sparkov-dataset.md).
