"""Features: base model features from a transaction's own fields, and personal layer features
from the same cardholder's strictly earlier transactions.

Personal layer features never read ``is_fraud``. ``cc_num`` and ``merchant`` group a cardholder's
history and are never returned as features. Two checks at the bottom of this module guard that:
``assert_matches_slow_rebuild`` and ``assert_blind_to_future``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_detector.data import TIME_COLUMN

DAY = 86_400  # seconds

# --- Base model features ----------------------------------------------------------------------

# The dataset's 14 categories, in sorted order. The order fixes the categorical codes the models see.
CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness", "home",
    "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos", "travel",
]
CHANNELS = ["in store", "online", "unspecified"]

DATE_ONLY_FEATURES = ["amount", "category", "payment_channel", "day_of_week", "is_weekend", "day_of_month"]
WITH_HOUR_FEATURES = DATE_ONLY_FEATURES + ["hour"]


def payment_channel(category: pd.Series) -> pd.Series:
    """Plaid's payment channel, read off the ``_net`` / ``_pos`` suffix of the dataset's category."""
    channel = np.select(
        [category.str.endswith("_net"), category.str.endswith("_pos")],
        ["online", "in store"],
        default="unspecified",
    )
    return pd.Series(pd.Categorical(channel, categories=CHANNELS), index=category.index)


def build_base_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Plaid-available features of each transaction on its own. ``hour`` is optional: see WITH_HOUR_FEATURES."""
    when = frame[TIME_COLUMN]
    return pd.DataFrame(
        {
            "amount": frame["amt"],
            "category": pd.Categorical(frame["category"], categories=CATEGORIES),
            "payment_channel": payment_channel(frame["category"]),
            "day_of_week": when.dt.day_of_week,
            "is_weekend": (when.dt.day_of_week >= 5).astype(int),
            "day_of_month": when.dt.day,
            "hour": when.dt.hour,
        }
    )


# --- Personal layer features ------------------------------------------------------------------

FEATURE_GROUPS = {
    "usual amount": ["history_count", "amount_vs_usual", "amount_zscore", "amount_vs_max",
                     "amount_vs_usual_in_category"],
    "novelty": ["is_new_merchant", "merchant_count", "is_new_category", "category_share"],
    "recent spend": ["spend_1d", "count_1d", "spend_7d", "spend_1d_vs_usual", "days_since_last"],
}
# Every feature calculated from the transaction's own amount. Each rises with the amount.
AMOUNT_FEATURES = ["amount", "amount_vs_usual", "amount_zscore", "amount_vs_max", "amount_vs_usual_in_category",
                   "spend_1d_vs_usual"]
PERSONAL_FEATURES = [feature for group in FEATURE_GROUPS.values() for feature in group]

# The two clocks "earlier" is measured on, mapped to build_personal_features' ``to_the_day`` argument.
CLOCKS = {"to the day": True, "to the second": False}


def earlier(frame: pd.DataFrame, keys: list[str], value: str | None = None) -> pd.Series:
    """Count, or sum of `value`, over rows that share `keys` and have a strictly earlier `clock`."""
    same_clock = keys + ["clock"]
    if value is None:
        return frame.groupby(keys).cumcount() - frame.groupby(same_clock).cumcount()
    return frame.groupby(keys)[value].cumsum() - frame.groupby(same_clock)[value].cumsum()


def earlier_extreme(frame: pd.DataFrame, value: str, how: str) -> pd.Series:
    """Running `how` (cummax or shift) of `value` per cardholder, over rows with a strictly earlier `clock`."""
    running = getattr(frame.groupby("cc_num")[value], how)()
    before_this_row = running if how == "shift" else running.groupby(frame["cc_num"]).shift()
    # Rows sharing a clock value all take the value of the first of them. A cardholder's very first rows have
    # nothing earlier and stay empty.
    first_at_this_clock = ~frame.duplicated(["cc_num", "clock"])
    return before_this_row.where(first_at_this_clock).groupby(frame["cc_num"]).ffill()


def earlier_within(frame: pd.DataFrame, seconds: int) -> tuple[np.ndarray, np.ndarray]:
    """Spend and count per cardholder in the window [clock - seconds, clock)."""
    span = 10**10  # larger than any clock value, so each cardholder gets its own key range
    key = frame["card"].to_numpy() * span + frame["clock_seconds"].to_numpy()
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    running_spend = np.concatenate([[0.0], np.cumsum(frame["amt"].to_numpy()[order])])
    start = np.searchsorted(sorted_key, sorted_key - seconds, side="left")
    stop = np.searchsorted(sorted_key, sorted_key, side="left")
    spend, count = np.empty(len(frame)), np.empty(len(frame), dtype=int)
    spend[order] = running_spend[stop] - running_spend[start]
    count[order] = stop - start
    return spend.round(2), count


def build_personal_features(timeline: pd.DataFrame, to_the_day: bool) -> pd.DataFrame:
    """History features for every transaction. `timeline` must be sorted by time.

    ``to_the_day`` picks the clock: earlier calendar days only (for banks that give no time of
    day), or everything up to the second before the transaction.
    """
    when = timeline[TIME_COLUMN]
    clock = when.dt.floor("D") if to_the_day else when
    frame = timeline[["cc_num", "merchant", "category", "amt"]].assign(
        clock=clock,
        clock_seconds=(clock - when.min().floor("D")).dt.total_seconds().astype("int64"),
        card=pd.factorize(timeline["cc_num"])[0],
        amt_squared=timeline["amt"] ** 2,
    )
    amount = frame["amt"]

    count = earlier(frame, ["cc_num"])
    has_history = count > 0
    mean = (earlier(frame, ["cc_num"], "amt") / count).where(has_history)
    variance = (earlier(frame, ["cc_num"], "amt_squared") / count - mean**2).clip(lower=0)
    spread = np.sqrt(variance).where(count > 1)

    category_count = earlier(frame, ["cc_num", "category"])
    category_mean = (earlier(frame, ["cc_num", "category"], "amt") / category_count).where(category_count > 0)
    merchant_count = earlier(frame, ["cc_num", "merchant"])

    spend_1d, count_1d = earlier_within(frame, DAY)
    spend_7d, _ = earlier_within(frame, 7 * DAY)
    first_seen = frame.groupby("cc_num")["clock_seconds"].transform("min")
    days_of_history = ((frame["clock_seconds"] - first_seen) / DAY).clip(lower=1)
    usual_daily_spend = (earlier(frame, ["cc_num"], "amt") / days_of_history).where(has_history)
    last_seen = earlier_extreme(frame, "clock_seconds", "shift")

    return pd.DataFrame(
        {
            "history_count": count,
            "amount_vs_usual": amount / mean,
            "amount_zscore": (amount - mean) / spread.where(spread > 0),
            "amount_vs_max": amount / earlier_extreme(frame, "amt", "cummax"),
            "amount_vs_usual_in_category": amount / category_mean,
            "is_new_merchant": (merchant_count == 0).astype(int),
            "merchant_count": merchant_count,
            "is_new_category": (category_count == 0).astype(int),
            "category_share": (category_count / count).where(has_history),
            "spend_1d": spend_1d,
            "count_1d": count_1d,
            "spend_7d": spend_7d,
            "spend_1d_vs_usual": (spend_1d + amount) / usual_daily_spend,
            "days_since_last": (frame["clock_seconds"] - last_seen) / DAY,
        }
    )


def build_personal_features_on_both_clocks(timeline: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {clock: build_personal_features(timeline, to_the_day) for clock, to_the_day in CLOCKS.items()}


# --- Checks: no personal layer feature sees the present or the future --------------------------


def slow_personal_features(timeline: pd.DataFrame, own_rows: dict, row_number: int, to_the_day: bool) -> dict:
    """One transaction's history features, recomputed the obvious way.

    Take the cardholder's rows (``own_rows`` is ``timeline.groupby("cc_num").indices``), keep only
    those strictly earlier, aggregate.
    """
    row = timeline.iloc[row_number]
    own = timeline.iloc[own_rows[row["cc_num"]]]
    own_clock = own[TIME_COLUMN].dt.floor("D") if to_the_day else own[TIME_COLUMN]
    now = row[TIME_COLUMN].floor("D") if to_the_day else row[TIME_COLUMN]
    past, past_clock = own[own_clock < now], own_clock[own_clock < now]
    assert (past[TIME_COLUMN] < row[TIME_COLUMN]).all()
    amount = row["amt"]
    last_day = past[past_clock >= now - pd.Timedelta(days=1)]
    last_week = past[past_clock >= now - pd.Timedelta(days=7)]
    in_category = past[past["category"] == row["category"]]
    at_merchant = past[past["merchant"] == row["merchant"]]
    if len(past) == 0:
        compared = dict.fromkeys(["amount_vs_usual", "amount_zscore", "amount_vs_max", "category_share",
                                  "spend_1d_vs_usual", "days_since_last"], np.nan)
    else:
        spread = past["amt"].std(ddof=0) if len(past) > 1 else np.nan
        days_of_history = max((now - past_clock.min()) / pd.Timedelta(days=1), 1)
        compared = {
            "amount_vs_usual": amount / past["amt"].mean(),
            "amount_zscore": (amount - past["amt"].mean()) / spread if spread > 0 else np.nan,
            "amount_vs_max": amount / past["amt"].max(),
            "category_share": len(in_category) / len(past),
            "spend_1d_vs_usual": (last_day["amt"].sum() + amount) / (past["amt"].sum() / days_of_history),
            "days_since_last": (now - past_clock.max()) / pd.Timedelta(days=1),
        }
    return compared | {
        "history_count": len(past),
        "amount_vs_usual_in_category": amount / in_category["amt"].mean() if len(in_category) else np.nan,
        "is_new_merchant": int(len(at_merchant) == 0),
        "merchant_count": len(at_merchant),
        "is_new_category": int(len(in_category) == 0),
        "spend_1d": last_day["amt"].sum(),
        "count_1d": len(last_day),
        "spend_7d": last_week["amt"].sum(),
    }


def assert_matches_slow_rebuild(
    timeline: pd.DataFrame, fast: pd.DataFrame, sample: np.ndarray, to_the_day: bool
) -> tuple[int, int]:
    """Raise unless ``fast`` equals the slow rebuild on the sampled row numbers.

    Returns how many transactions and features were compared.
    """
    own_rows = timeline.groupby("cc_num").indices
    slow = pd.DataFrame([slow_personal_features(timeline, own_rows, i, to_the_day) for i in sample], index=sample)
    assert set(slow.columns) == set(PERSONAL_FEATURES)
    np.testing.assert_allclose(fast.loc[sample, PERSONAL_FEATURES].to_numpy(float),
                               slow[PERSONAL_FEATURES].to_numpy(float), rtol=1e-6, atol=1e-6, equal_nan=True)
    return slow.shape


def assert_blind_to_future(timeline: pd.DataFrame, full: pd.DataFrame, cuts: list[int], to_the_day: bool) -> None:
    """Raise unless features rebuilt on a timeline cut off at each row number equal ``full`` up to that row.

    If any feature used a later transaction, removing the later transactions would change it.
    """
    for stop in cuts:
        truncated = build_personal_features(timeline.iloc[:stop], to_the_day=to_the_day)
        pd.testing.assert_frame_equal(truncated, full.iloc[:stop], check_exact=False, rtol=1e-9, atol=1e-9)


# --- Exploration only -------------------------------------------------------------------------


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Used in exploration only: distance carries no fraud signal here."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
