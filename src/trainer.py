import logging
import pickle
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import yaml

from src.evaluator import EvaluationResult, evaluate_model, find_optimal_threshold
from src.model import IsolationForestModel, XGBoostModel

logger = logging.getLogger(__name__)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def time_based_split(
    df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-user chronological split into train | val | test.

    Splits each user's transactions by time so no future data leaks into
    training — matches real deployment where the model only sees past data.
    """
    train_parts, val_parts, test_parts = [], [], []

    for _, group in df.groupby("user_id"):
        group = group.sort_values("timestamp")
        n = len(group)
        train_end = int(n * (1 - test_size - val_size))
        val_end = int(n * (1 - test_size))
        train_parts.append(group.iloc[:train_end])
        val_parts.append(group.iloc[train_end:val_end])
        test_parts.append(group.iloc[val_end:])

    return pd.concat(train_parts), pd.concat(val_parts), pd.concat(test_parts)


def train_and_evaluate(
    df: pd.DataFrame, feature_cols: List[str]
) -> Tuple[IsolationForestModel, XGBoostModel, List[EvaluationResult]]:
    cfg = load_config()
    artifacts_dir = Path(cfg["artifacts"]["dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = time_based_split(
        df,
        test_size=cfg["training"]["test_size"],
        val_size=cfg["training"]["val_size"],
    )

    logger.info(
        "Split  →  train: %d | val: %d | test: %d",
        len(train_df), len(val_df), len(test_df),
    )
    logger.info(
        "Fraud  →  train: %d | val: %d | test: %d",
        train_df["is_fraud"].sum(), val_df["is_fraud"].sum(), test_df["is_fraud"].sum(),
    )

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df["is_fraud"]
    y_val = val_df["is_fraud"]
    y_test = test_df["is_fraud"]

    fp_cost = cfg["training"]["cost"]["false_positive"]
    fn_cost = cfg["training"]["cost"]["false_negative"]
    results: List[EvaluationResult] = []

    # ── Isolation Forest (unsupervised baseline) ──────────────────────────────
    logger.info("Training Isolation Forest …")
    if_cfg = cfg["models"]["isolation_forest"]
    if_model = IsolationForestModel(
        n_estimators=if_cfg["n_estimators"],
        contamination=if_cfg["contamination"],
        random_state=if_cfg["random_state"],
    ).fit(X_train)

    # Threshold selected on val set — never on test set
    val_scores_if = if_model.score(X_val)
    threshold_if = find_optimal_threshold(y_val.values, val_scores_if)

    test_scores_if = if_model.score(X_test)
    result_if = evaluate_model("IsolationForest", y_test, test_scores_if, threshold_if, fp_cost, fn_cost)
    results.append(result_if)

    if_model.save(cfg["artifacts"]["isolation_forest"])
    with open(cfg["artifacts"]["threshold_if"], "wb") as f:
        pickle.dump(threshold_if, f)
    logger.info("IsolationForest saved.")

    # ── XGBoost (supervised) ─────────────────────────────────────────────────
    logger.info("Training XGBoost …")
    xgb_cfg = cfg["models"]["xgboost"]
    xgb_model = XGBoostModel(
        n_estimators=xgb_cfg["n_estimators"],
        max_depth=xgb_cfg["max_depth"],
        learning_rate=xgb_cfg["learning_rate"],
        scale_pos_weight=xgb_cfg["scale_pos_weight"],
        random_state=xgb_cfg["random_state"],
    ).fit(X_train, y_train)

    val_scores_xgb = xgb_model.score(X_val)
    threshold_xgb = find_optimal_threshold(y_val.values, val_scores_xgb)

    test_scores_xgb = xgb_model.score(X_test)
    result_xgb = evaluate_model("XGBoost", y_test, test_scores_xgb, threshold_xgb, fp_cost, fn_cost)
    results.append(result_xgb)

    xgb_model.save(cfg["artifacts"]["xgboost"])
    with open(cfg["artifacts"]["threshold_xgb"], "wb") as f:
        pickle.dump(threshold_xgb, f)
    logger.info("XGBoost saved.")

    return if_model, xgb_model, results
