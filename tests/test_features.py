import pandas as pd
import numpy as np
import pytest

from src.features import (
    FEATURE_COLS,
    add_amount_features,
    add_velocity_features,
    add_novelty_features,
    add_time_features,
    build_features,
    compute_realtime_features,
)

EXPECTED_COLS = [
    "amount", "amount_zscore", "velocity_1h", "velocity_24h",
    "merchant_new", "device_new", "location_new",
    "hour_of_day", "is_weekend", "time_since_last_tx_hrs",
]


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id":   [1, 1, 1, 2, 2],
        "amount":    [100.0, 200.0, 500.0, 50.0, 75.0],
        "merchant":  ["groceries", "electronics", "groceries", "food", "food"],
        "device":    ["mobile", "mobile", "laptop", "tablet", "tablet"],
        "location":  ["NYC", "NYC", "LA", "Chicago", "Chicago"],
        "timestamp": pd.to_datetime([
            "2024-01-01 10:00:00",  # Monday
            "2024-01-01 10:30:00",
            "2024-01-01 11:30:00",
            "2024-01-06 15:00:00",  # Saturday
            "2024-01-06 15:20:00",
        ]),
        "is_fraud": [0, 0, 1, 0, 0],
    })


# ── Amount features ───────────────────────────────────────────────────────────

class TestAmountFeatures:
    def test_column_created(self, sample_df):
        df = add_amount_features(sample_df.copy())
        assert "amount_zscore" in df.columns

    def test_per_user_zero_mean(self, sample_df):
        df = add_amount_features(sample_df.copy())
        for _, group in df.groupby("user_id"):
            assert abs(group["amount_zscore"].mean()) < 0.01

    def test_single_row_user_no_crash(self):
        df = pd.DataFrame({
            "user_id": [1], "amount": [200.0], "merchant": ["g"],
            "device": ["m"], "location": ["NYC"],
            "timestamp": ["2024-01-01"], "is_fraud": [0],
        })
        result = add_amount_features(df)
        assert "amount_zscore" in result.columns


# ── Velocity features ─────────────────────────────────────────────────────────

class TestVelocityFeatures:
    def test_both_columns_created(self, sample_df):
        df = add_velocity_features(sample_df.copy())
        assert "velocity_1h" in df.columns
        assert "velocity_24h" in df.columns

    def test_first_transaction_zero_velocity(self, sample_df):
        df = add_velocity_features(sample_df.copy())
        for _, group in df.groupby("user_id"):
            group = group.sort_values("timestamp")
            assert group.iloc[0]["velocity_1h"] == 0
            assert group.iloc[0]["velocity_24h"] == 0

    def test_within_1h_window_counted(self, sample_df):
        df = add_velocity_features(sample_df.copy())
        user1 = df[df["user_id"] == 1].sort_values("timestamp")
        # tx1=10:30 — tx0=10:00 is 30min before → inside 1h window
        assert user1.iloc[1]["velocity_1h"] == 1

    def test_within_24h_but_outside_1h(self, sample_df):
        df = add_velocity_features(sample_df.copy())
        user1 = df[df["user_id"] == 1].sort_values("timestamp")
        # tx2=11:30 — tx0=10:00 is 90min before → outside 1h, inside 24h
        assert user1.iloc[2]["velocity_1h"] <= 1
        assert user1.iloc[2]["velocity_24h"] >= 1


# ── Novelty features ──────────────────────────────────────────────────────────

class TestNoveltyFeatures:
    def test_columns_created(self, sample_df):
        df = add_novelty_features(sample_df.copy())
        assert "merchant_new" in df.columns
        assert "device_new" in df.columns
        assert "location_new" in df.columns

    def test_first_transaction_all_new(self, sample_df):
        df = add_novelty_features(sample_df.copy())
        for _, group in df.groupby("user_id"):
            first = group.sort_values("timestamp").iloc[0]
            assert first["merchant_new"] == 1
            assert first["device_new"] == 1
            assert first["location_new"] == 1

    def test_repeat_merchant_not_new(self, sample_df):
        df = add_novelty_features(sample_df.copy())
        user1 = df[df["user_id"] == 1].sort_values("timestamp")
        assert user1.iloc[2]["merchant_new"] == 0  # groceries seen before

    def test_new_device_flagged(self, sample_df):
        df = add_novelty_features(sample_df.copy())
        user1 = df[df["user_id"] == 1].sort_values("timestamp")
        assert user1.iloc[2]["device_new"] == 1  # laptop is new


# ── Time features ─────────────────────────────────────────────────────────────

class TestTimeFeatures:
    def test_columns_created(self, sample_df):
        df = add_time_features(sample_df.copy())
        assert "hour_of_day" in df.columns
        assert "is_weekend" in df.columns
        assert "time_since_last_tx_hrs" in df.columns

    def test_hour_of_day_range(self, sample_df):
        df = add_time_features(sample_df.copy())
        assert df["hour_of_day"].between(0, 23).all()

    def test_is_weekend_correct(self, sample_df):
        df = add_time_features(sample_df.copy())
        # 2024-01-01 is Monday → is_weekend=0
        # 2024-01-06 is Saturday → is_weekend=1
        monday_rows = df[df["timestamp"].astype(str).str.startswith("2024-01-01")]
        saturday_rows = df[df["timestamp"].astype(str).str.startswith("2024-01-06")]
        assert (monday_rows["is_weekend"] == 0).all()
        assert (saturday_rows["is_weekend"] == 1).all()

    def test_first_transaction_zero_gap(self, sample_df):
        df = add_time_features(sample_df.copy())
        for _, group in df.groupby("user_id"):
            first = group.sort_values("timestamp").iloc[0]
            assert first["time_since_last_tx_hrs"] == 0.0

    def test_time_gap_positive(self, sample_df):
        df = add_time_features(sample_df.copy())
        for _, group in df.groupby("user_id"):
            group = group.sort_values("timestamp")
            assert (group["time_since_last_tx_hrs"] >= 0).all()


# ── build_features ────────────────────────────────────────────────────────────

class TestBuildFeatures:
    def test_returns_correct_columns(self, sample_df):
        df, feature_cols = build_features(sample_df.copy())
        assert feature_cols == EXPECTED_COLS
        for col in EXPECTED_COLS:
            assert col in df.columns

    def test_feature_cols_constant_matches(self):
        assert FEATURE_COLS == EXPECTED_COLS

    def test_no_nulls(self, sample_df):
        df, feature_cols = build_features(sample_df.copy())
        assert df[feature_cols].isnull().sum().sum() == 0

    def test_original_rows_preserved(self, sample_df):
        df, _ = build_features(sample_df.copy())
        assert len(df) == len(sample_df)


# ── compute_realtime_features ─────────────────────────────────────────────────

class TestRealtimeFeatures:
    TX = {
        "user_id": 1, "amount": 200.0, "merchant": "groceries",
        "device": "mobile", "location": "NYC",
        "timestamp": "2024-01-01 10:00:00",  # Monday, 10am
    }

    def test_cold_start_all_defaults(self):
        features = compute_realtime_features(self.TX, [])
        assert features["amount"] == 200.0
        assert features["amount_zscore"] == 0.0
        assert features["velocity_1h"] == 0
        assert features["velocity_24h"] == 0
        assert features["time_since_last_tx_hrs"] == 0.0
        assert features["merchant_new"] == 1
        assert features["device_new"] == 1
        assert features["location_new"] == 1
        assert features["hour_of_day"] == 10
        assert features["is_weekend"] == 0

    def test_returns_all_feature_cols(self):
        features = compute_realtime_features(self.TX, [])
        assert set(features.keys()) == set(FEATURE_COLS)

    def test_known_merchant_not_new(self):
        history = [{"amount": 100.0, "merchant": "groceries", "device": "mobile",
                    "location": "NYC", "timestamp": "2024-01-01 09:30:00"}]
        features = compute_realtime_features(self.TX, history)
        assert features["merchant_new"] == 0

    def test_new_device_flagged(self):
        history = [{"amount": 100.0, "merchant": "groceries", "device": "laptop",
                    "location": "NYC", "timestamp": "2024-01-01 09:30:00"}]
        tx = {**self.TX, "device": "mobile"}
        features = compute_realtime_features(tx, history)
        assert features["device_new"] == 1

    def test_velocity_window_1h_correct(self):
        history = [
            {"amount": 100.0, "merchant": "g", "device": "m", "location": "NYC",
             "timestamp": "2024-01-01 08:00:00"},   # 2h ago → outside 1h
            {"amount": 100.0, "merchant": "g", "device": "m", "location": "NYC",
             "timestamp": "2024-01-01 09:30:00"},   # 30min ago → inside 1h
        ]
        features = compute_realtime_features(self.TX, history)
        assert features["velocity_1h"] == 1
        assert features["velocity_24h"] == 2  # both within 24h

    def test_weekend_flag(self):
        tx_weekend = {**self.TX, "timestamp": "2024-01-06 15:00:00"}  # Saturday
        features = compute_realtime_features(tx_weekend, [])
        assert features["is_weekend"] == 1

    def test_zscore_high_for_anomalous_amount(self):
        history = [{"amount": 100.0, "merchant": "g", "device": "m", "location": "NYC",
                    "timestamp": "2024-01-01 09:00:00"},
                   {"amount": 100.0, "merchant": "g", "device": "m", "location": "NYC",
                    "timestamp": "2024-01-01 09:30:00"}]
        tx = {**self.TX, "amount": 10000.0}
        features = compute_realtime_features(tx, history)
        assert features["amount_zscore"] > 5.0

    def test_time_since_last_tx(self):
        history = [{"amount": 100.0, "merchant": "g", "device": "m", "location": "NYC",
                    "timestamp": "2024-01-01 08:00:00"}]  # 2 hours before TX
        features = compute_realtime_features(self.TX, history)
        assert abs(features["time_since_last_tx_hrs"] - 2.0) < 0.01
