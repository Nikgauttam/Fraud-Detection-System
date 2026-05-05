"""Latency benchmark for feature computation and model inference.

Measures:
  - Batch feature computation (1000 rows)
  - Real-time feature computation (single transaction)
  - IsolationForest inference (single transaction)
  - XGBoost inference (single transaction)
  - End-to-end (features + inference) for both models

Usage:
    python benchmark.py
"""
import pickle
import statistics
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.features import build_features, compute_realtime_features


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _pct(data: list, p: float) -> float:
    return sorted(data)[int(p * len(data))]


def _report(label: str, latencies_ms: list) -> None:
    print(
        f"  {label:<45}  "
        f"avg={statistics.mean(latencies_ms):6.3f}ms  "
        f"p50={_pct(latencies_ms, 0.50):6.3f}ms  "
        f"p95={_pct(latencies_ms, 0.95):6.3f}ms  "
        f"p99={_pct(latencies_ms, 0.99):6.3f}ms  "
        f"max={max(latencies_ms):6.3f}ms"
    )


def benchmark_batch_features(n_runs: int = 50, batch_size: int = 1000) -> None:
    print(f"\n--- Batch Feature Computation ({batch_size} rows, {n_runs} runs) ---")
    cfg = load_config()
    df = pd.read_csv(cfg["data"]["output_path"]).head(batch_size)

    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        build_features(df.copy())
        latencies.append((time.perf_counter() - t0) * 1000)

    _report(f"build_features (batch={batch_size})", latencies)


def benchmark_realtime(n_runs: int = 1000) -> None:
    cfg = load_config()

    if_path = Path(cfg["artifacts"]["isolation_forest"])
    xgb_path = Path(cfg["artifacts"]["xgboost"])

    if not if_path.exists():
        print("\nModels not found — run `python train.py` first.")
        return

    if_model = joblib.load(if_path)
    with open(cfg["artifacts"]["threshold_if"], "rb") as f:
        threshold_if = pickle.load(f)

    xgb_model = joblib.load(xgb_path) if xgb_path.exists() else None
    threshold_xgb = None
    if xgb_model:
        with open(cfg["artifacts"]["threshold_xgb"], "rb") as f:
            threshold_xgb = pickle.load(f)

    # Simulate realistic user with some history
    history = [
        {"amount": 120.0, "merchant": "groceries", "device": "mobile", "location": "NYC",
         "timestamp": "2024-01-01 09:00:00"},
        {"amount": 80.0,  "merchant": "food",       "device": "mobile", "location": "NYC",
         "timestamp": "2024-01-01 09:30:00"},
        {"amount": 200.0, "merchant": "electronics", "device": "mobile", "location": "NYC",
         "timestamp": "2024-01-01 09:45:00"},
    ]
    tx = {
        "user_id": 1, "amount": 5000.0, "merchant": "luxury",
        "device": "laptop", "location": "Miami",
        "timestamp": "2024-01-01 10:00:00",
    }

    print(f"\n--- Real-time Inference ({n_runs} runs) ---")

    # Feature computation only
    lat_feat = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        compute_realtime_features(tx, history)
        lat_feat.append((time.perf_counter() - t0) * 1000)
    _report("compute_realtime_features", lat_feat)

    # IsolationForest: features + inference
    lat_if = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        feats = compute_realtime_features(tx, history)
        X = pd.DataFrame([feats])
        score = float(-if_model.decision_function(X)[0])
        _ = score >= threshold_if
        lat_if.append((time.perf_counter() - t0) * 1000)
    _report("IsolationForest  (features + inference)", lat_if)

    # XGBoost: features + inference
    if xgb_model:
        lat_xgb = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            feats = compute_realtime_features(tx, history)
            X = pd.DataFrame([feats])
            score = float(xgb_model.predict_proba(X)[:, 1][0])
            _ = score >= threshold_xgb
            lat_xgb.append((time.perf_counter() - t0) * 1000)
        _report("XGBoost          (features + inference)", lat_xgb)


if __name__ == "__main__":
    benchmark_batch_features()
    benchmark_realtime()
    print()
