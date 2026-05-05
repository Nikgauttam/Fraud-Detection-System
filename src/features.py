import numpy as np
import pandas as pd

FEATURE_COLS = [
    "amount",
    "amount_zscore",
    "velocity_1h",
    "velocity_24h",
    "merchant_new",
    "device_new",
    "location_new",
    "hour_of_day",
    "is_weekend",
    "time_since_last_tx_hrs",
]


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    df["amount_zscore"] = (
        df.groupby("user_id")["amount"]
        .transform(lambda x: (x - x.mean()) / (x.std() + 1e-5))
    )
    return df


def _add_velocity_window(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    """Count per-user transactions in the N-hour window before each transaction.

    Uses binary search (searchsorted) for O(n log n) complexity.
    """
    window = np.timedelta64(hours, "h")
    parts = []
    for _, group in df.groupby("user_id"):
        ts = group["timestamp"].values  # sorted datetime64[ns]
        cutoffs = ts - window
        left_indices = np.searchsorted(ts, cutoffs, side="left")
        counts = np.arange(len(ts)) - left_indices
        parts.append(pd.Series(counts, index=group.index))
    df[f"velocity_{hours}h"] = pd.concat(parts)
    return df


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["user_id", "timestamp"]).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = _add_velocity_window(df, hours=1)
    df = _add_velocity_window(df, hours=24)
    return df


def add_novelty_features(df: pd.DataFrame) -> pd.DataFrame:
    """Mark first-ever occurrence of merchant/device/location per user.

    Uses cumcount() — fully vectorized, no Python loops.
    """
    df = df.sort_values(["user_id", "timestamp"]).copy()
    for col in ("merchant", "device", "location"):
        df[f"{col}_new"] = (df.groupby(["user_id", col]).cumcount() == 0).astype(int)
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal features from the transaction timestamp."""
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)

    # Hours elapsed since this user's previous transaction (0 for their first)
    df = df.sort_values(["user_id", "timestamp"])
    df["time_since_last_tx_hrs"] = (
        df.groupby("user_id")["timestamp"]
        .diff()
        .dt.total_seconds()
        .div(3600)
        .fillna(0)
    )
    return df


def build_features(df: pd.DataFrame):
    df = df.copy()
    df = add_amount_features(df)
    df = add_velocity_features(df)   # also parses timestamp
    df = add_novelty_features(df)
    df = add_time_features(df)
    return df, FEATURE_COLS


def compute_realtime_features(tx: dict, user_history: list) -> dict:
    """Compute all features for one transaction using the user's stored history.

    This is the real-time equivalent of build_features() — no full dataset scan.
    """
    now = pd.to_datetime(tx["timestamp"])
    amount = float(tx["amount"])

    if user_history:
        amounts = [h["amount"] for h in user_history]
        mean_amt = float(np.mean(amounts))
        std_amt = float(np.std(amounts)) + 1e-5
        amount_zscore = (amount - mean_amt) / std_amt

        cutoff_1h = now - pd.Timedelta(hours=1)
        cutoff_24h = now - pd.Timedelta(hours=24)
        velocity_1h = sum(1 for h in user_history if pd.to_datetime(h["timestamp"]) >= cutoff_1h)
        velocity_24h = sum(1 for h in user_history if pd.to_datetime(h["timestamp"]) >= cutoff_24h)

        last_ts = pd.to_datetime(user_history[-1]["timestamp"])
        time_since_last_tx_hrs = (now - last_ts).total_seconds() / 3600

        seen_merchants = {h["merchant"] for h in user_history}
        seen_devices = {h["device"] for h in user_history}
        seen_locations = {h["location"] for h in user_history}
    else:
        amount_zscore = 0.0
        velocity_1h = 0
        velocity_24h = 0
        time_since_last_tx_hrs = 0.0
        seen_merchants = set()
        seen_devices = set()
        seen_locations = set()

    return {
        "amount": amount,
        "amount_zscore": amount_zscore,
        "velocity_1h": velocity_1h,
        "velocity_24h": velocity_24h,
        "merchant_new": int(tx["merchant"] not in seen_merchants),
        "device_new": int(tx["device"] not in seen_devices),
        "location_new": int(tx["location"] not in seen_locations),
        "hour_of_day": now.hour,
        "is_weekend": int(now.dayofweek >= 5),
        "time_since_last_tx_hrs": time_since_last_tx_hrs,
    }
