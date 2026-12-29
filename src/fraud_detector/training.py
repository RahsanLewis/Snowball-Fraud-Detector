"""Training: the time split and the XGBoost settings shared by every model.

Split by time, never at random: the earliest 85% of the train file trains, the latest 15%
validates (early stopping and threshold choice), and the test file is scored once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from fraud_detector.features import AMOUNT_FEATURES

RANDOM_SEED = 42
VALIDATION_FRACTION = 0.15
SPLITS = ("train", "validation", "test")


def split_rows(
    train_file_rows: int, timeline_rows: int, validation_fraction: float = VALIDATION_FRACTION
) -> dict[str, slice]:
    """Row ranges of the three splits in a timeline whose first ``train_file_rows`` rows are the train file."""
    cut = int(train_file_rows * (1 - validation_fraction))
    return {
        "train": slice(0, cut),
        "validation": slice(cut, train_file_rows),
        "test": slice(train_file_rows, timeline_rows),
    }


@dataclass(frozen=True)
class Dataset:
    """A timeline's feature tables and labels, cut into train, validation and test."""

    rows: dict[str, slice]
    y: dict[str, pd.Series]
    tables: dict[str | None, pd.DataFrame]  # clock -> every feature built on it; None -> base features only

    def design(self, features: list[str], clock: str | None, split: str) -> pd.DataFrame:
        """The model input for one split: the named features, with history built on ``clock`` (None for no history)."""
        return self.tables[clock].iloc[self.rows[split]][features]


def make_dataset(
    timeline: pd.DataFrame,
    train_file_rows: int,
    base_features: pd.DataFrame,
    personal_features: dict[str, pd.DataFrame] | None = None,
) -> Dataset:
    rows = split_rows(train_file_rows, len(timeline))
    y = {split: timeline["is_fraud"].iloc[where] for split, where in rows.items()}
    tables: dict[str | None, pd.DataFrame] = {None: base_features}
    for clock, table in (personal_features or {}).items():
        tables[clock] = pd.concat([base_features, table], axis=1)
    return Dataset(rows, y, tables)


def train_model(
    dataset: Dataset,
    features: list[str],
    clock: str | None = None,
    *,
    use_train: np.ndarray | None = None,
    use_validation: np.ndarray | None = None,
    higher_amount_never_safer: bool = False,
) -> XGBClassifier:
    """Fit on the train split. Stops when validation PR AUC has not improved for 50 rounds.

    ``use_train`` and ``use_validation`` are a yes/no per row of their split, to leave rows out.
    With ``higher_amount_never_safer``, raising the amount can never lower the score, everything else equal.
    The defaults are how notebooks 02 to 04 train; ``scripts/train_model.py`` uses all three.
    """
    use_train = slice(None) if use_train is None else use_train
    use_validation = slice(None) if use_validation is None else use_validation
    limits = {}
    if higher_amount_never_safer:
        limits["monotone_constraints"] = {name: 1 for name in AMOUNT_FEATURES if name in features}
    model = XGBClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        **limits,
    )
    model.fit(
        dataset.design(features, clock, "train")[use_train], dataset.y["train"][use_train],
        eval_set=[(dataset.design(features, clock, "validation")[use_validation],
                   dataset.y["validation"][use_validation])],
        verbose=False,
    )
    return model
