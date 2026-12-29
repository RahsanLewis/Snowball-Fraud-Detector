"""Compare alerts before and after the per-category large purchase rule, on Sparkov's validation split.

Usage:
    python scripts/measure_large_purchase_rule.py [--data-dir data/raw]

"Before" is the flat rule this one replaced: $500 or more, at least twice the user's largest earlier
purchase in any category, at a new merchant, after 60 days. Both use the saved model, its threshold,
the no-history rule and the habit rule. The test file is loaded but none of its rows are used.

What Sparkov cannot test: a channel is recorded only for grocery, shopping and misc; fuel and other
transport are one category, all judged as fuel here; every merchant has a name; each user has one card.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detector.data import HISTORY_COLUMNS, RAW_DATA_DIR, TIME_COLUMN, load_timeline
from fraud_detector.features import payment_channel
from fraud_detector.plaid import limit_category
from fraud_detector.scoring import (
    LARGE_PURCHASE_MIN_DAYS, judge_large_purchases, largest_earlier_purchase, load_model, matches_habit,
    score_timeline,
)
from fraud_detector.training import split_rows

FLAT_LIMIT, FLAT_MULTIPLE = 500.0, 2.0


def flat_rule(user: pd.DataFrame, judged: pd.DataFrame) -> pd.Series:
    """The rule before per-category limits."""
    day = user[TIME_COLUMN].dt.floor("D")
    return (judged["new_merchant"] & (user["amt"] >= FLAT_LIMIT)
            & (user["amt"] >= FLAT_MULTIPLE * largest_earlier_purchase(user))
            & (day - day.min() >= pd.Timedelta(days=LARGE_PURCHASE_MIN_DAYS)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the large purchase rule before and after.")
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    timeline, train_file_rows = load_timeline(HISTORY_COLUMNS, parser.parse_args().data_dir)
    timeline = timeline.iloc[:train_file_rows].copy()
    # The columns the rules read, as the Plaid adapter would give them.
    timeline["transaction_id"] = timeline.index
    timeline["merchant_name"] = timeline["merchant"]
    timeline["limit_category"] = [limit_category(category, "TRANSPORTATION_GAS") for category in timeline["category"]]
    channel = payment_channel(timeline["category"]).astype(object)
    timeline["channel"] = channel.where(channel != "unspecified", None)

    scored = score_timeline(timeline, load_model())
    model_alert, has_history = scored["alert"].to_numpy(), ~scored["not_enough_history"].to_numpy()
    without = np.zeros(len(timeline), dtype=bool)
    before, after, unusual = without.copy(), without.copy(), without.copy()
    for rows in timeline.groupby("cc_num").indices.values():
        user = timeline.iloc[rows].reset_index(drop=True)
        judged = judge_large_purchases(user)
        without[rows] = model_alert[rows] & ~matches_habit(user, model_alert[rows])
        before[rows], after[rows] = flat_rule(user, judged), judged["large"]
        unusual[rows] = judged["large"] & judged["unusual_channel"]
    before, after = (without | (rule & ~model_alert & has_history) for rule in (before, after))

    fraud = timeline["is_fraud"].to_numpy() == 1
    normal_user = (timeline.groupby("cc_num")["is_fraud"].transform("min") == 0).to_numpy()
    day = timeline[TIME_COLUMN].dt.floor("D")
    age = (day - day.groupby(timeline["cc_num"]).transform("min")).dt.days.to_numpy()
    year = (age >= LARGE_PURCHASE_MIN_DAYS) & (age < LARGE_PURCHASE_MIN_DAYS + 365)
    validation = np.zeros(len(timeline), dtype=bool)
    validation[split_rows(train_file_rows, train_file_rows)["validation"]] = True
    users, all_users = (timeline["cc_num"][where].nunique() for where in (validation & normal_user, normal_user))

    results = {}
    for name, alert in {"no large purchase rule": without, "before: flat $500": before,
                        "after: per category": after}.items():
        caught, false = (alert & fraud & validation).sum(), (alert & ~fraud & validation).sum()
        results[name] = {
            "frauds caught": caught, "false alerts": false,
            "precision %": round(caught / (caught + false) * 100, 1),
            "recall %": round(caught / (fraud & validation).sum() * 100, 1),
            "false alerts per user": round(false / users, 3),
            "added per user, year after wait": round((alert & ~without & ~fraud & year).sum() / all_users, 2),
        }
    print(f"Validation: {day[validation].nunique()} days, {users} normal users, {(fraud & validation).sum()} frauds\n")
    print(pd.DataFrame(results).T.to_string())
    print(f"\nFalse alerts added against before: {(after & ~before & ~fraud & validation).sum()}, "
          f"removed: {(before & ~after & ~fraud & validation).sum()}. By category:")
    print(timeline["limit_category"][after & ~before & ~fraud & validation].value_counts().to_string())
    print(f"\nPurchases in the train file that met the unusual channel limit: {unusual.sum()}")


if __name__ == "__main__":
    main()
