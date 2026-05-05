import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MERCHANT_CATEGORIES = [
    "groceries", "electronics", "fashion", "food", "travel",
    "gaming", "health", "luxury", "fuel", "utilities",
    "entertainment", "sports", "education", "pharmacy", "home",
]
DEVICES = ["mobile", "laptop", "tablet", "smartwatch"]
LOCATIONS = [
    "NYC", "LA", "Chicago", "Houston", "Miami",
    "Seattle", "Boston", "Dallas", "Phoenix", "Denver",
    "Atlanta", "Vegas", "Portland", "Detroit", "Austin",
]


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def generate_user_profiles(num_users: int = 5000) -> dict:
    users = {}
    for user_id in range(num_users):
        tier = np.random.choice(["low", "medium", "high"], p=[0.4, 0.4, 0.2])

        if tier == "low":
            mean_amount = np.random.uniform(50, 300)
        elif tier == "medium":
            mean_amount = np.random.uniform(300, 1200)
        else:
            mean_amount = np.random.uniform(1200, 5000)

        users[user_id] = {
            "tier": tier,
            "mean_amount": mean_amount,
            "std_amount": mean_amount * 0.3,
            "preferred_categories": random.sample(MERCHANT_CATEGORIES, k=random.randint(3, 5)),
            "primary_device": random.choice(DEVICES),
            "primary_location": random.choice(LOCATIONS),
            # Each user has 1-3 secondary locations they occasionally visit
            "secondary_locations": random.sample(LOCATIONS, k=random.randint(1, 3)),
        }
    return users


def generate_transactions(users: dict, num_transactions: int = 500000, fraud_rate: float = 0.02) -> pd.DataFrame:
    transactions = []
    start_time = datetime.now() - timedelta(days=365)

    for i in range(num_transactions):
        user_id = np.random.randint(0, len(users))
        user = users[user_id]

        # Distribute transactions non-uniformly across the year (more realistic)
        offset_minutes = int(np.random.uniform(0, 365 * 24 * 60))
        timestamp = start_time + timedelta(minutes=offset_minutes)

        is_fraud = np.random.rand() < fraud_rate

        if not is_fraud:
            amount = max(np.random.normal(user["mean_amount"], user["std_amount"]), 1.0)
            merchant = np.random.choice(user["preferred_categories"])
            device = user["primary_device"]
            # Occasionally use a secondary location (realistic travel)
            if np.random.rand() < 0.1:
                location = np.random.choice(user["secondary_locations"])
            else:
                location = user["primary_location"]
        else:
            fraud_type = np.random.choice(["amount", "device_location", "velocity"], p=[0.4, 0.4, 0.2])

            if fraud_type == "amount":
                amount = user["mean_amount"] * np.random.uniform(4, 10)
                merchant = random.choice(MERCHANT_CATEGORIES)
                device = user["primary_device"]
                location = user["primary_location"]

            elif fraud_type == "device_location":
                amount = max(np.random.normal(user["mean_amount"], user["std_amount"]), 1.0)
                merchant = random.choice(MERCHANT_CATEGORIES)
                device = random.choice([d for d in DEVICES if d != user["primary_device"]])
                location = random.choice([l for l in LOCATIONS if l != user["primary_location"]
                                          and l not in user["secondary_locations"]])
            else:  # velocity burst
                amount = max(np.random.normal(user["mean_amount"], user["std_amount"]), 1.0)
                merchant = random.choice(MERCHANT_CATEGORIES)
                device = user["primary_device"]
                location = user["primary_location"]
                timestamp += timedelta(seconds=np.random.randint(10, 120))

        transactions.append([user_id, amount, merchant, device, location, timestamp, int(is_fraud)])

    df = pd.DataFrame(
        transactions,
        columns=["user_id", "amount", "merchant", "device", "location", "timestamp", "is_fraud"],
    )
    # Sort by timestamp for realistic ordering
    return df.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    cfg = load_config()
    print(f"Generating {cfg['data']['num_transactions']:,} transactions for {cfg['data']['num_users']:,} users …")
    users = generate_user_profiles(cfg["data"]["num_users"])
    df = generate_transactions(users, cfg["data"]["num_transactions"], cfg["data"]["fraud_rate"])
    Path(cfg["data"]["output_path"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg["data"]["output_path"], index=False)
    print(f"Dataset saved  →  {len(df):,} transactions  |  {df['is_fraud'].sum():,} fraud ({df['is_fraud'].mean():.2%})")
