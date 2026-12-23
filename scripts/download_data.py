"""Download the Sparkov credit card fraud dataset from Kaggle into data/raw/.

Usage:
    .venv/bin/python scripts/download_data.py

Public Kaggle datasets usually download without a login. If Kaggle asks for
credentials, create an API token on kaggle.com and save it under ~/.kaggle/
(never inside this repository), then run the script again.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import kagglehub

DATASET_HANDLE = "kartik2112/fraud-detection"
EXPECTED_FILES = ("fraudTrain.csv", "fraudTest.csv")
RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download_dataset(destination: Path = RAW_DATA_DIR) -> list[Path]:
    """Fetch the dataset and copy its CSV files into ``destination``."""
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


def main() -> int:
    try:
        copied = download_dataset()
    except Exception as error:  # report any download failure with a clear hint
        print(f"Download failed: {error}", file=sys.stderr)
        print(
            "If this is an authentication error, save a Kaggle API token under "
            "~/.kaggle/ and retry.",
            file=sys.stderr,
        )
        return 1

    for path in copied:
        size_mb = path.stat().st_size / 1_000_000
        print(f"{path.relative_to(RAW_DATA_DIR.parents[1])}  {size_mb:,.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
