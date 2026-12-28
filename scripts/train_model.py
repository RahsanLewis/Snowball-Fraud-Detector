"""Train the date-only base + personal model the way notebook 03 does, and save it.

Usage:
    .venv/bin/python scripts/train_model.py

Writes the model, its alert threshold and its feature list to models/base_personal_date_only/.
Those files are committed, because the public demo runs on them: see
docs/adr/0002-commit-the-demo-model.md before committing a new model. The saved model is then loaded back and scored on the test file, and the script
fails if those results differ from notebook 03's.
"""

from __future__ import annotations

import sys

from fraud_detector.data import HISTORY_COLUMNS, load_timeline
from fraud_detector.evaluation import PRECISION_FLOOR, result_row, scores, threshold_for_precision
from fraud_detector.features import CLOCKS, build_base_features, build_personal_features
from fraud_detector.scoring import (
    DATE_ONLY_MODEL_CLOCK, DATE_ONLY_MODEL_FEATURES, MODELS_DIR, SavedModel, load_model, save_model,
)
from fraud_detector.training import make_dataset, train_model

# "base + personal, date only" in notebooks/03_personal_layer.ipynb. Update both together.
NOTEBOOK_03 = {
    "threshold": 0.3630,
    "PR AUC": 0.8225,
    "precision @ floor": 0.8898,
    "recall @ floor": 0.6513,
    "alerts @ floor": 1570,
    "true alerts @ floor": 1397,
    "false alerts @ floor": 173,
}


def main() -> int:
    features, clock = DATE_ONLY_MODEL_FEATURES, DATE_ONLY_MODEL_CLOCK
    timeline, train_file_rows = load_timeline(HISTORY_COLUMNS)
    history = {clock: build_personal_features(timeline, to_the_day=CLOCKS[clock])}
    dataset = make_dataset(timeline, train_file_rows, build_base_features(timeline), history)
    y = dataset.y

    model = train_model(dataset, features, clock)
    print(f"trained: best round {model.best_iteration}, validation PR AUC {model.best_score:.4f}")
    validation_scores = scores(model, dataset, features, clock, "validation")
    threshold = threshold_for_precision(y["validation"], validation_scores, PRECISION_FLOOR)
    if threshold is None:
        print(f"No threshold reaches {PRECISION_FLOOR:.0%} precision on validation.", file=sys.stderr)
        return 1

    def results_of(a_model) -> dict:
        row = result_row(y["validation"], scores(a_model, dataset, features, clock, "validation"),
                         y["test"], scores(a_model, dataset, features, clock, "test"), threshold)
        return {name: round(float(value), 6) for name, value in row.items()}

    results = {"precision floor": PRECISION_FLOOR} | results_of(model)
    directory = save_model(SavedModel(model, features, clock, threshold, results))
    print(f"saved to {directory.relative_to(MODELS_DIR.parent)}")

    loaded = load_model(directory)
    reloaded_results = results_of(loaded.model)
    print(f"\n{'saved model on the test file':<30}{'saved':>10}{'notebook 03':>14}")
    mismatches = []
    for name, expected in NOTEBOOK_03.items():
        actual = reloaded_results[name]
        matches = round(actual, 4) == expected
        mismatches += [] if matches else [name]
        print(f"{name:<30}{actual:>10.4f}{expected:>14.4f}{'' if matches else '   <- differs'}")
    if loaded.features != features or loaded.threshold != threshold or loaded.clock != clock:
        mismatches.append("saved details")
    if mismatches:
        print(f"\nThe saved model does not match notebook 03: {', '.join(mismatches)}.", file=sys.stderr)
        return 1
    print("\nThe saved model matches notebook 03.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
