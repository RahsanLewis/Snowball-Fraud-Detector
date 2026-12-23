"""Data loading: fetch the Sparkov files from Kaggle and read them into data frames.

The dataset ships as two files split by time at 2020-06-21. ``load_timeline`` joins them into one
timeline, which is what features, training and evaluation work on.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

DATASET_HANDLE = "kartik2112/fraud-detection"
TRAIN_FILE, TEST_FILE = "fraudTrain.csv", "fraudTest.csv"
EXPECTED_FILES = (TRAIN_FILE, TEST_FILE)
RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# `unix_time` disagrees with this column, so it is the only clock used.
TIME_COLUMN = "trans_date_trans_time"
# All the base model needs. Demographics, merchant names, locations and identifiers are left out.
BASE_COLUMNS = [TIME_COLUMN, "category", "amt", "is_fraud"]
# `cc_num` and `merchant` group a cardholder's history for the personal layer. Never model inputs.
HISTORY_COLUMNS = [TIME_COLUMN, "cc_num", "merchant", "category", "amt", "is_fraud"]


def download_dataset(destination: Path = RAW_DATA_DIR) -> list[Path]:
    """Fetch the dataset and copy its CSV files into ``destination``."""
    import kagglehub  # only needed for the download, so not loaded with every notebook

    cache_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))

    missing = [name for name in EXPECTED_FILES if not (cache_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Kaggle download at {cache_dir} is missing expected files: {missing}"
        )

    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in EXPECTED_FILES:
        target = destination / name
        shutil.copy2(cache_dir / name, target)
        copied.append(target)
    return copied


def load_raw(name: str, data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """One file with every column, in file order, for exploration. Adds a ``split`` column (train or test)."""
    frame = pd.read_csv(data_dir / name, index_col=0, parse_dates=[TIME_COLUMN, "dob"])
    frame["split"] = name.removeprefix("fraud").removesuffix(".csv").lower()
    return frame


def load_transactions(name: str, columns: list[str], data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """The given columns of one file, sorted by time."""
    frame = pd.read_csv(data_dir / name, usecols=columns, parse_dates=[TIME_COLUMN])
    return frame.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)


def load_timeline(columns: list[str], data_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, int]:
    """Both files as one timeline sorted by time, and the number of rows that came from the train file.

    The train file's rows come first, so ``timeline.iloc[:train_file_rows]`` is the train file.
    """
    train_file = load_transactions(TRAIN_FILE, columns, data_dir)
    test_file = load_transactions(TEST_FILE, columns, data_dir)
    timeline = pd.concat([train_file, test_file], ignore_index=True)
    assert timeline[TIME_COLUMN].is_monotonic_increasing
    return timeline, len(train_file)
