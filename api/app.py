import logging
import pickle
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from src.features import compute_realtime_features

logger = logging.getLogger(__name__)

# Shared application state — populated during lifespan startup
_state: dict = {}


def _load_config() -> dict:
    for candidate in ("configs/config.yaml", "../configs/config.yaml"):
        p = Path(candidate)
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f)
    raise FileNotFoundError("configs/config.yaml not found. Run from project root.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = _load_config()

    if_path = Path(cfg["artifacts"]["isolation_forest"])
    xgb_path = Path(cfg["artifacts"]["xgboost"])

    if not if_path.exists():
        raise RuntimeError(f"Model not found at {if_path}. Run `python train.py` first.")

    logger.info("Loading models …")
    _state["if_model"] = joblib.load(if_path)

    with open(cfg["artifacts"]["threshold_if"], "rb") as f:
        _state["threshold_if"] = pickle.load(f)

    if xgb_path.exists():
        _state["xgb_model"] = joblib.load(xgb_path)
        with open(cfg["artifacts"]["threshold_xgb"], "rb") as f:
            _state["threshold_xgb"] = pickle.load(f)
    else:
        logger.warning("XGBoost model not found — falling back to IsolationForest only.")
        _state["xgb_model"] = None

    _state["user_history"] = defaultdict(list)
    _state["max_history"] = cfg["api"].get("max_user_history", 100)
    _state["config"] = cfg
    logger.info("Startup complete.")
    yield
    _state.clear()


app = FastAPI(
    title="Fraud Detection API",
    description="Real-time transaction fraud scoring using Isolation Forest + XGBoost.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────────

class Transaction(BaseModel):
    user_id: int
    amount: float
    merchant: str
    device: str
    location: str
    timestamp: str

    @field_validator("amount")
    @classmethod
    def amount_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("amount must be positive")
        return v


class ScoreResponse(BaseModel):
    user_id: int
    is_fraud: bool
    risk_level: str
    if_score: float
    xgb_score: Optional[float]
    threshold_if: float
    model_used: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
async def health():
    return {
        "status": "ok",
        "models_loaded": "if_model" in _state,
        "xgboost_available": _state.get("xgb_model") is not None,
    }


@app.get("/stats", tags=["ops"])
async def stats():
    user_history = _state.get("user_history", {})
    return {
        "users_tracked": len(user_history),
        "total_transactions_in_memory": sum(len(v) for v in user_history.values()),
    }


@app.post("/score", response_model=ScoreResponse, tags=["scoring"])
async def score_transaction(tx: Transaction):
    if "if_model" not in _state:
        raise HTTPException(status_code=503, detail="Models not loaded yet.")

    history = _state["user_history"][tx.user_id]

    # Compute behavioural features from user's transaction history
    features = compute_realtime_features(tx.model_dump(), history)
    X = pd.DataFrame([features])

    # Isolation Forest score
    if_score = float(-_state["if_model"].decision_function(X)[0])
    threshold_if = float(_state["threshold_if"])

    # XGBoost score (preferred when available)
    xgb_score: Optional[float] = None
    is_fraud_xgb: Optional[bool] = None
    if _state.get("xgb_model") is not None:
        xgb_score = float(_state["xgb_model"].predict_proba(X)[:, 1][0])
        is_fraud_xgb = xgb_score >= float(_state["threshold_xgb"])

    if is_fraud_xgb is not None:
        is_fraud = is_fraud_xgb
        model_used = "xgboost"
    else:
        is_fraud = if_score >= threshold_if
        model_used = "isolation_forest"

    # Update rolling history (cap at max_history to bound memory)
    history.append(tx.model_dump())
    max_h = _state.get("max_history", 100)
    if len(history) > max_h:
        history.pop(0)

    return ScoreResponse(
        user_id=tx.user_id,
        is_fraud=is_fraud,
        risk_level="HIGH" if is_fraud else "LOW",
        if_score=if_score,
        xgb_score=xgb_score,
        threshold_if=threshold_if,
        model_used=model_used,
    )


@app.delete("/users/{user_id}/history", tags=["ops"])
async def clear_user_history(user_id: int):
    """Clear stored transaction history for a user (e.g. after account reset)."""
    if user_id in _state.get("user_history", {}):
        del _state["user_history"][user_id]
        return {"message": f"History cleared for user {user_id}."}
    return {"message": f"No history found for user {user_id}."}
