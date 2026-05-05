"""API tests — models are mocked so no trained artifacts are required."""
import numpy as np
import pytest
from collections import defaultdict
from contextlib import asynccontextmanager
from unittest.mock import MagicMock


def _make_if_model(score: float = -0.1):
    m = MagicMock()
    m.decision_function.return_value = np.array([score])
    return m


def _make_xgb_model(fraud_prob: float = 0.1):
    m = MagicMock()
    m.predict_proba.return_value = np.array([[1 - fraud_prob, fraud_prob]])
    return m


@asynccontextmanager
async def _noop_lifespan(app):
    yield


@pytest.fixture
def client():
    """TestClient with mocked models injected directly into _state."""
    from api.app import app, _state

    # Replace lifespan so TestClient doesn't try to load files from disk
    app.router.lifespan_context = _noop_lifespan

    _state.update({
        "if_model": _make_if_model(score=-0.1),   # low anomaly → legit
        "xgb_model": _make_xgb_model(fraud_prob=0.05),
        "threshold_if": 0.05,
        "threshold_xgb": 0.50,
        "user_history": defaultdict(list),
        "max_history": 100,
    })

    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c

    _state.clear()


@pytest.fixture
def fraud_client():
    """Client whose mocked models always predict FRAUD."""
    from api.app import app, _state

    app.router.lifespan_context = _noop_lifespan

    _state.update({
        "if_model": _make_if_model(score=0.9),    # high anomaly
        "xgb_model": _make_xgb_model(fraud_prob=0.95),
        "threshold_if": 0.05,
        "threshold_xgb": 0.50,
        "user_history": defaultdict(list),
        "max_history": 100,
    })

    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c

    _state.clear()


VALID_TX = {
    "user_id": 1,
    "amount": 150.0,
    "merchant": "groceries",
    "device": "mobile",
    "location": "NYC",
    "timestamp": "2024-01-01T10:00:00",
}


# ── Health / Stats ─────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_returns_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_models_loaded_flag(self, client):
        r = client.get("/health")
        assert r.json()["models_loaded"] is True


class TestStatsEndpoint:
    def test_returns_200(self, client):
        assert client.get("/stats").status_code == 200

    def test_initial_zero_users(self, client):
        r = client.get("/stats").json()
        assert r["users_tracked"] == 0
        assert r["total_transactions_in_memory"] == 0

    def test_users_tracked_after_score(self, client):
        client.post("/score", json=VALID_TX)
        r = client.get("/stats").json()
        assert r["users_tracked"] == 1
        assert r["total_transactions_in_memory"] == 1


# ── Score endpoint ─────────────────────────────────────────────────────────────

class TestScoreEndpoint:
    def test_legit_transaction(self, client):
        r = client.post("/score", json=VALID_TX)
        assert r.status_code == 200
        data = r.json()
        assert data["is_fraud"] is False
        assert data["risk_level"] == "LOW"
        assert data["user_id"] == 1
        assert "if_score" in data
        assert "xgb_score" in data
        assert "model_used" in data

    def test_fraud_transaction(self, fraud_client):
        r = fraud_client.post("/score", json=VALID_TX)
        assert r.status_code == 200
        data = r.json()
        assert data["is_fraud"] is True
        assert data["risk_level"] == "HIGH"

    def test_response_schema_fields(self, client):
        data = client.post("/score", json=VALID_TX).json()
        required = {"user_id", "is_fraud", "risk_level", "if_score", "xgb_score", "threshold_if", "model_used"}
        assert required.issubset(data.keys())

    def test_xgb_used_when_available(self, client):
        data = client.post("/score", json=VALID_TX).json()
        assert data["model_used"] == "xgboost"

    def test_history_accumulates(self, client):
        for _ in range(3):
            client.post("/score", json=VALID_TX)
        stats = client.get("/stats").json()
        assert stats["total_transactions_in_memory"] == 3


# ── Input validation ───────────────────────────────────────────────────────────

class TestInputValidation:
    def test_negative_amount_rejected(self, client):
        tx = {**VALID_TX, "amount": -100.0}
        assert client.post("/score", json=tx).status_code == 422

    def test_zero_amount_rejected(self, client):
        tx = {**VALID_TX, "amount": 0.0}
        assert client.post("/score", json=tx).status_code == 422

    def test_missing_field_rejected(self, client):
        tx = {k: v for k, v in VALID_TX.items() if k != "merchant"}
        assert client.post("/score", json=tx).status_code == 422

    def test_wrong_type_rejected(self, client):
        tx = {**VALID_TX, "user_id": "not_an_int"}
        assert client.post("/score", json=tx).status_code == 422


# ── History management ─────────────────────────────────────────────────────────

class TestUserHistory:
    def test_clear_history(self, client):
        client.post("/score", json=VALID_TX)
        r = client.delete(f"/users/{VALID_TX['user_id']}/history")
        assert r.status_code == 200
        stats = client.get("/stats").json()
        assert stats["total_transactions_in_memory"] == 0

    def test_clear_nonexistent_user(self, client):
        r = client.delete("/users/99999/history")
        assert r.status_code == 200  # graceful, not 404
