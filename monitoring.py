"""Model and data monitoring.

Run after training to check fraud rate trends, feature drift (PSI),
and model performance on the current dataset.
"""
import logging
import pickle
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score

from src.features import build_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index — detects distribution drift between two periods.

    PSI < 0.1   → no significant change
    PSI 0.1–0.2 → moderate change (monitor)
    PSI > 0.2   → significant drift (retrain)
    """
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    exp_counts = np.where(exp_counts == 0, 1e-6, exp_counts)
    act_counts = np.where(act_counts == 0, 1e-6, act_counts)

    return float(np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts)))


def fraud_rate_over_time(df: pd.DataFrame, freq: str = "D") -> pd.Series:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.set_index("timestamp")["is_fraud"].resample(freq).mean()


def plot_score_distributions(
    scores: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: str = "artifacts",
) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.hist(scores[labels == 0], bins=60, alpha=0.6, label="Legitimate", color="steelblue")
    ax.hist(scores[labels == 1], bins=60, alpha=0.6, label="Fraud", color="crimson")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Count")
    ax.set_title(f"{model_name} — Score Distribution")
    ax.legend()

    ax = axes[1]
    rolling_fraud = pd.Series(labels.astype(float)).rolling(500, min_periods=1).mean()
    ax.plot(rolling_fraud.values, color="darkorange", linewidth=1)
    ax.set_xlabel("Transaction Index")
    ax.set_ylabel("Rolling Fraud Rate (500-tx window)")
    ax.set_title("Fraud Rate Over Time")
    ax.axhline(labels.mean(), color="red", linestyle="--", alpha=0.5, label=f"Mean {labels.mean():.3f}")
    ax.legend()

    plt.tight_layout()
    out_path = f"{output_dir}/{model_name.lower().replace(' ', '_')}_monitor.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    logger.info("Plot saved → %s", out_path)


def run_report(data_path: str = None) -> None:
    cfg = load_config()
    data_path = data_path or cfg["data"]["output_path"]

    logger.info("Loading data …")
    df = pd.read_csv(data_path)
    df, feature_cols = build_features(df)

    print(f"\n{'='*54}")
    print("  FRAUD DETECTION — MONITORING REPORT")
    print(f"{'='*54}")
    print(f"  Total transactions : {len(df):>10,}")
    print(f"  Fraud transactions : {df['is_fraud'].sum():>10,}")
    print(f"  Fraud rate         : {df['is_fraud'].mean():>10.4%}")
    print(f"  Avg amount         : ${df['amount'].mean():>9,.2f}")
    print(f"  Max amount         : ${df['amount'].max():>9,.2f}")
    print(f"  Avg velocity (1h)  : {df['velocity_1h'].mean():>10.2f}")

    print(f"\n--- Fraud Rate by Day (sample) ---")
    daily = fraud_rate_over_time(df)
    for date, rate in list(daily.items())[:7]:
        bar = "█" * int(rate * 500)
        print(f"  {str(date)[:10]}  {rate:.4%}  {bar}")

    # Feature drift: first half vs second half
    print(f"\n--- Feature Drift (PSI: first 50% → last 50%) ---")
    half = len(df) // 2
    for col in feature_cols:
        psi = compute_psi(df[col].values[:half], df[col].values[half:])
        status = "OK" if psi < 0.1 else ("WARNING" if psi < 0.2 else "DRIFT DETECTED")
        print(f"  {col:<20}  PSI={psi:.4f}  [{status}]")

    # Model performance
    if_path = Path(cfg["artifacts"]["isolation_forest"])
    if if_path.exists():
        print(f"\n--- IsolationForest Performance on Full Dataset ---")
        if_model = joblib.load(if_path)
        with open(cfg["artifacts"]["threshold_if"], "rb") as fh:
            threshold_if = pickle.load(fh)

        X = df[feature_cols]
        scores = -if_model.decision_function(X)
        preds = (scores >= threshold_if).astype(int)
        y = df["is_fraud"]

        print(f"  Precision : {precision_score(y, preds, zero_division=0):.4f}")
        print(f"  Recall    : {recall_score(y, preds, zero_division=0):.4f}")
        print(f"  F1        : {f1_score(y, preds, zero_division=0):.4f}")
        plot_score_distributions(scores, y.values, "IsolationForest")

    xgb_path = Path(cfg["artifacts"]["xgboost"])
    if xgb_path.exists():
        print(f"\n--- XGBoost Performance on Full Dataset ---")
        xgb_model = joblib.load(xgb_path)
        with open(cfg["artifacts"]["threshold_xgb"], "rb") as fh:
            threshold_xgb = pickle.load(fh)

        X = df[feature_cols]
        scores_xgb = xgb_model.predict_proba(X)[:, 1]
        preds_xgb = (scores_xgb >= threshold_xgb).astype(int)
        y = df["is_fraud"]

        print(f"  Precision : {precision_score(y, preds_xgb, zero_division=0):.4f}")
        print(f"  Recall    : {recall_score(y, preds_xgb, zero_division=0):.4f}")
        print(f"  F1        : {f1_score(y, preds_xgb, zero_division=0):.4f}")
        plot_score_distributions(scores_xgb, y.values, "XGBoost")

    print(f"\n{'='*54}")
    print("  Report complete.")


if __name__ == "__main__":
    run_report()
