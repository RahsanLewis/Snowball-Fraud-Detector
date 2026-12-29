"""Train the date-only base + personal model that is in use, and save it.

Usage:
    python scripts/train_model.py [--data-dir data/raw]

It differs from notebook 03's model in three ways, explained in docs/adr/0003 and notebook 05:

- cards that only commit fraud are left out of training,
- a higher amount can never lower the score, and
- training stops, and the alert threshold is chosen, on validation without the two most unrealistic
  patterns (gas fraud and fraud-only cards).

Writes the model, its alert threshold and its feature list to models/base_personal_date_only_v2/. Those
files are committed, because the public demo runs on them: see docs/adr/0002-commit-the-demo-model.md
before committing a new model. The model is then loaded back, and the script fails if its validation
results differ from notebook 05's. The test file is never opened.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from fraud_detector.data import HISTORY_COLUMNS, RAW_DATA_DIR, TRAIN_FILE, load_transactions
from fraud_detector.evaluation import PRECISION_FLOOR, at_threshold, on_fraud_only_card, scores, threshold_for_precision
from fraud_detector.features import CLOCKS, build_base_features, build_personal_features
from fraud_detector.patterns import has_unrealistic_pattern
from fraud_detector.scoring import (
    DATE_ONLY_MODEL_CLOCK, DATE_ONLY_MODEL_FEATURES, MODELS_DIR, SavedModel, load_model, save_model,
)
from fraud_detector.training import make_dataset, train_model

# The model alone, without the alert rules, as in notebook 05. Update both together.
NOTEBOOK_05 = {
    "threshold": 0.4796,
    "PR AUC, original": 0.7109,
    "precision, original": 0.9107,
    "recall, original": 0.4863,
    "PR AUC, without two patterns": 0.7447,
    "precision, without two patterns": 0.9013,
    "recall, without two patterns": 0.5418,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and save the date-only model.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    data_dir = parser.parse_args().data_dir

    features, clock = DATE_ONLY_MODEL_FEATURES, DATE_ONLY_MODEL_CLOCK
    timeline = load_transactions(TRAIN_FILE, HISTORY_COLUMNS, data_dir)
    history = {clock: build_personal_features(timeline, to_the_day=CLOCKS[clock])}
    dataset = make_dataset(timeline, len(timeline), build_base_features(timeline), history)
    y = dataset.y["validation"]
    # Fraud-only cards are read off the train split's labels for training, and the whole train file's here.
    use_train = ~on_fraud_only_card(timeline.iloc[dataset.rows["train"]]).to_numpy()
    kept = ~has_unrealistic_pattern(timeline).iloc[dataset.rows["validation"]].to_numpy()

    model = train_model(dataset, features, clock, use_train=use_train, use_validation=kept,
                        higher_amount_never_safer=True)
    print(f"trained: best round {model.best_iteration}, {(~use_train).sum()} rows on fraud-only cards left out")
    threshold = threshold_for_precision(y[kept], scores(model, dataset, features, clock, "validation")[kept],
                                        PRECISION_FLOOR)
    if threshold is None:
        print(f"No threshold reaches {PRECISION_FLOOR:.0%} precision on validation.", file=sys.stderr)
        return 1

    def results_of(a_model) -> dict:
        score = scores(a_model, dataset, features, clock, "validation")
        results = {"threshold": threshold}
        for name, rows in {"original": np.ones(len(y), dtype=bool), "without two patterns": kept}.items():
            flagged = at_threshold(y[rows], score[rows], threshold)
            results |= {f"PR AUC, {name}": average_precision_score(y[rows], score[rows]),
                        f"precision, {name}": flagged["precision"], f"recall, {name}": flagged["recall"]}
        return {name: round(float(value), 6) for name, value in results.items()}

    results = {"precision floor": PRECISION_FLOOR, "measured on": "validation, without the alert rules"}
    directory = save_model(SavedModel(model, features, clock, threshold, results | results_of(model)))
    print(f"saved to {directory.relative_to(MODELS_DIR.parent)}")

    loaded = load_model(directory)
    actual = results_of(loaded.model)
    print(f"\n{'saved model on validation':<34}{'saved':>10}{'notebook 05':>14}")
    mismatches = []
    for name, value in actual.items():
        expected = NOTEBOOK_05.get(name)
        matches = expected is not None and round(value, 4) == expected
        mismatches += [] if matches else [name]
        print(f"{name:<34}{value:>10.4f}{expected if expected is not None else '-':>14}{'' if matches else '   <- differs'}")
    if loaded.features != features or loaded.threshold != threshold or loaded.clock != clock:
        mismatches.append("saved details")
    if mismatches:
        print(f"\nThe saved model does not match notebook 05: {', '.join(mismatches)}.", file=sys.stderr)
        return 1
    print("\nThe saved model matches notebook 05.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
