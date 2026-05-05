# Fraud Detection System

Real-time transaction fraud detection using **Isolation Forest** (unsupervised baseline) and **XGBoost** (supervised), served through a **FastAPI** REST API with per-user behavioural feature computation.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                      Fraud Detection System                          │
│                                                                      │
│  ┌─────────────────┐   ┌──────────────────────┐   ┌──────────────┐  │
│  │  Data Layer      │   │   Feature Layer       │   │ Model Layer  │  │
│  │─────────────────│   │──────────────────────│   │──────────────│  │
│  │ Synthetic data  │──▶│ amount_zscore        │──▶│ Isolation    │  │
│  │ generator with  │   │ velocity_1h          │   │ Forest       │  │
│  │ 3 fraud types:  │   │ merchant_new         │   │              │  │
│  │  • high amount  │   │ device_new           │   │ XGBoost      │  │
│  │  • new device/  │   │ location_new         │   │ Classifier   │  │
│  │    location     │   │                      │   │              │  │
│  │  • velocity     │   │ Real-time: user       │   │ Threshold    │  │
│  │    burst        │   │ history dict          │   │ optimised on │  │
│  └─────────────────┘   └──────────────────────┘   │ val set      │  │
│                                                    └──────────────┘  │
│  ┌─────────────────────────┐   ┌──────────────────────────────────┐  │
│  │  Serving Layer           │   │  Monitoring Layer                │  │
│  │─────────────────────────│   │──────────────────────────────────│  │
│  │ FastAPI REST API         │   │ Fraud rate over time             │  │
│  │ POST /score              │   │ Feature drift (PSI)              │  │
│  │ Per-user rolling history │   │ Score distributions (plots)      │  │
│  │ Pydantic validation      │   │ Model performance on live data   │  │
│  └─────────────────────────┘   └──────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Features

| Feature | Description | Fraud Signal |
|---|---|---|
| `amount` | Raw transaction amount | Unusually high spend |
| `amount_zscore` | Per-user z-score of amount | Deviation from user's normal |
| `velocity_1h` | Transactions in the last 1 hour | Rapid burst activity |
| `velocity_24h` | Transactions in the last 24 hours | Day-level burst detection |
| `merchant_new` | First-time merchant for this user | Unfamiliar vendor |
| `device_new` | First-time device for this user | New device usage |
| `location_new` | First-time location for this user | Geographic anomaly |
| `hour_of_day` | Hour of the transaction (0–23) | Unusual hours (e.g. 2–5am) |
| `is_weekend` | Whether transaction is on a weekend | Different risk profile |
| `time_since_last_tx_hrs` | Hours since user's previous transaction | Dormant account suddenly active |

---

## Model Comparison

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Cost |
|---|---|---|---|---|---|---|
| Isolation Forest | 0.7380 | 0.6255 | 0.6771 | 0.9545 | 0.7088 | $8,199 |
| **XGBoost** | **0.9605** | **0.8936** | **0.9258** | **0.9654** | **0.9261** | **$2,276** |

> Evaluated on a held-out test set (last 20% of each user's transactions chronologically). Cost = FP×$1 + FN×$10.

**Why both models?** IsolationForest is a useful unsupervised baseline — it works even without labels. XGBoost uses the available labels and outperforms it significantly, which is the expected result. Showing both and explaining the trade-off demonstrates ML judgement.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python src/data_generator.py
```

### 3. Train both models

```bash
python train.py
```

### 4. Start the API

```bash
uvicorn api.app:app --reload
```

### 5. Score a transaction

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 1,
    "amount": 5000,
    "merchant": "luxury",
    "device": "tablet",
    "location": "Miami",
    "timestamp": "2024-01-15T10:30:00"
  }'
```

### 6. Simulate a live stream

```bash
python simulate_stream.py
```

### 7. Run monitoring report

```bash
python monitoring.py
```

### 8. Run latency benchmark

```bash
python benchmark.py
```

---

## Docker

```bash
# Generate data and train models locally first, then:
docker-compose up --build

# Or manually:
docker build -t fraud-api .
docker run -p 8000:8000 \
  -v $(pwd)/artifacts:/app/artifacts \
  fraud-api
```

---

## Running Tests

```bash
pytest tests/ -v
```

No trained models needed — tests mock all ML dependencies.

---

## API Reference

### `POST /score`

Score a transaction for fraud in real time.

**Request body:**
```json
{
  "user_id": 1,
  "amount": 5000.0,
  "merchant": "luxury",
  "device": "tablet",
  "location": "Miami",
  "timestamp": "2024-01-15T10:30:00"
}
```

**Response:**
```json
{
  "user_id": 1,
  "is_fraud": true,
  "risk_level": "HIGH",
  "if_score": 0.1432,
  "xgb_score": 0.8871,
  "threshold_if": 0.0614,
  "model_used": "xgboost"
}
```

### `GET /health`
Returns model load status.

### `GET /stats`
Returns users tracked and total transactions in memory.

### `DELETE /users/{user_id}/history`
Clears the stored transaction history for a user.

---

## Design Decisions

**Time-based train/val/test split**
Random splits allow future data to leak into training. Per-user time-based splits mirror real deployment: the model is always trained on past transactions and evaluated on future ones.

**Threshold selected on validation set, not test set**
Selecting the classification threshold on the test set is data leakage — it inflates reported metrics. We use a dedicated validation split for threshold selection and report final metrics only on the held-out test set.

**Per-user history in the API**
Features like `velocity_1h` and `amount_zscore` require historical context per user. The API maintains a rolling window of the last 100 transactions per user in memory. Without this, every single-transaction request would have meaningless features (velocity=0, zscore=0 always).

**O(n log n) velocity computation**
The original implementation used nested Python loops — O(n²) per user. The fixed version uses `numpy.searchsorted` on sorted timestamp arrays, reducing complexity to O(n log n). At 1M transactions this is the difference between seconds and hours.

**XGBoost `scale_pos_weight`**
At 2% fraud rate the class ratio is ~49:1. Setting `scale_pos_weight=49` tells XGBoost to penalise false negatives ~49× more than false positives, which is correct given that missing a fraud is far more costly than a false alarm.

**Cost-based evaluation**
Standard accuracy is meaningless at 2% fraud rate (a model predicting "never fraud" gets 98% accuracy). We use a cost matrix: FN costs 10× more than FP, reflecting real business loss from undetected fraud vs. customer friction.

---

## Project Structure

```
fraud-detection-system/
├── .github/workflows/ci.yml   # GitHub Actions CI
├── api/
│   ├── __init__.py
│   └── app.py                 # FastAPI REST API
├── src/
│   ├── __init__.py
│   ├── data_generator.py      # Synthetic transaction generator
│   ├── features.py            # Batch + real-time feature engineering
│   ├── model.py               # IsolationForest & XGBoost wrappers
│   ├── evaluator.py           # Metrics, cost evaluation, threshold optimisation
│   └── trainer.py             # End-to-end training pipeline
├── tests/
│   ├── test_features.py       # Feature engineering unit tests
│   ├── test_evaluator.py      # Evaluation logic unit tests
│   └── test_api.py            # API endpoint tests (mocked models)
├── configs/
│   └── config.yaml            # All hyperparameters and paths
├── artifacts/                 # Saved models and thresholds (gitignored)
├── data/raw/                  # Generated dataset (gitignored)
├── train.py                   # Training entry point
├── monitoring.py              # Data drift and model monitoring
├── simulate_stream.py         # Live API simulation
├── benchmark.py               # Latency benchmarking
├── Dockerfile
└── docker-compose.yml
```
