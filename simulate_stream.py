"""Simulate a live stream of transactions hitting the fraud detection API.

Usage:
    # Start the API first:
    uvicorn api.app:app --reload

    # Then in another terminal:
    python simulate_stream.py
"""
import random
import time
from datetime import datetime

import requests

API_URL = "http://localhost:8000/score"

USERS = list(range(1, 21))
MERCHANTS = ["groceries", "electronics", "fashion", "food", "travel", "gaming", "health", "luxury"]
DEVICES = ["mobile", "laptop", "tablet"]
LOCATIONS = ["NYC", "LA", "Chicago", "Houston", "Miami"]

# Simulate each user having typical behaviour
USER_PROFILES = {
    uid: {
        "mean_amount": random.uniform(100, 800),
        "primary_device": random.choice(DEVICES),
        "primary_location": random.choice(LOCATIONS),
        "preferred_merchants": random.sample(MERCHANTS, k=3),
    }
    for uid in USERS
}


def make_legit(user_id: int) -> dict:
    p = USER_PROFILES[user_id]
    return {
        "user_id": user_id,
        "amount": round(max(random.gauss(p["mean_amount"], p["mean_amount"] * 0.2), 1), 2),
        "merchant": random.choice(p["preferred_merchants"]),
        "device": p["primary_device"],
        "location": p["primary_location"],
        "timestamp": datetime.now().isoformat(),
    }


def make_fraud(user_id: int) -> dict:
    p = USER_PROFILES[user_id]
    fraud_type = random.choice(["high_amount", "new_device_location", "velocity_burst"])

    if fraud_type == "high_amount":
        return {
            "user_id": user_id,
            "amount": round(p["mean_amount"] * random.uniform(4, 10), 2),
            "merchant": random.choice(MERCHANTS),
            "device": p["primary_device"],
            "location": p["primary_location"],
            "timestamp": datetime.now().isoformat(),
        }
    elif fraud_type == "new_device_location":
        other_device = random.choice([d for d in DEVICES if d != p["primary_device"]])
        other_location = random.choice([l for l in LOCATIONS if l != p["primary_location"]])
        return {
            "user_id": user_id,
            "amount": round(max(random.gauss(p["mean_amount"], p["mean_amount"] * 0.2), 1), 2),
            "merchant": random.choice(MERCHANTS),
            "device": other_device,
            "location": other_location,
            "timestamp": datetime.now().isoformat(),
        }
    else:  # velocity burst — same profile, rapid repeat
        return {
            "user_id": user_id,
            "amount": round(max(random.gauss(p["mean_amount"], p["mean_amount"] * 0.1), 1), 2),
            "merchant": random.choice(p["preferred_merchants"]),
            "device": p["primary_device"],
            "location": p["primary_location"],
            "timestamp": datetime.now().isoformat(),
        }


def simulate(num_transactions: int = 200, fraud_rate: float = 0.15, delay_ms: float = 50) -> None:
    print(f"\nSimulating {num_transactions} transactions  |  fraud_rate={fraud_rate:.0%}  |  delay={delay_ms}ms\n")
    print(f"{'#':>5}  {'User':>4}  {'Amount':>9}  {'Label':>5}  {'Pred':>5}  {'Match':>5}  {'IF Score':>9}  {'XGB Score':>10}")
    print("-" * 72)

    total_fraud = 0
    detected = 0
    errors = 0

    for i in range(1, num_transactions + 1):
        user_id = random.choice(USERS)
        is_fraud_sim = random.random() < fraud_rate
        tx = make_fraud(user_id) if is_fraud_sim else make_legit(user_id)

        try:
            resp = requests.post(API_URL, json=tx, timeout=3)
            resp.raise_for_status()
            r = resp.json()

            label = "FRAUD" if is_fraud_sim else "LEGIT"
            pred = "FRAUD" if r["is_fraud"] else "LEGIT"
            match = "✓" if label == pred else "✗"
            xgb_str = f"{r['xgb_score']:.4f}" if r["xgb_score"] is not None else "  N/A  "

            if is_fraud_sim:
                total_fraud += 1
                if r["is_fraud"]:
                    detected += 1

            print(
                f"{i:>5}  {user_id:>4}  ${tx['amount']:>8.2f}  {label:>5}  {pred:>5}  {match:>5}  "
                f"{r['if_score']:>9.4f}  {xgb_str:>10}"
            )

        except requests.exceptions.ConnectionError:
            print("\nERROR: Cannot reach API. Start it with:\n  uvicorn api.app:app --reload\n")
            return
        except Exception as e:
            errors += 1
            print(f"  ERROR on tx {i}: {e}")

        time.sleep(delay_ms / 1000)

    print("\n" + "=" * 72)
    print(f"  Simulated fraud   : {total_fraud}")
    print(f"  Detected fraud    : {detected}")
    if total_fraud > 0:
        print(f"  Recall            : {detected / total_fraud:.4f}")
    print(f"  Errors            : {errors}")


if __name__ == "__main__":
    simulate(num_transactions=200, fraud_rate=0.15, delay_ms=30)
