"""Download the Sparkov credit card fraud dataset from Kaggle into data/raw/.

Usage:
    .venv/bin/python scripts/download_data.py

Public Kaggle datasets usually download without a login. If Kaggle asks for
credentials, create an API token on kaggle.com and save it under ~/.kaggle/
(never inside this repository), then run the script again.
"""

from __future__ import annotations

import sys

from fraud_detector.data import RAW_DATA_DIR, download_dataset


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
