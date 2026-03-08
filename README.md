<div align="center">

# 🛡️ Real-Time Fraud Detection Pipeline

**Production-grade streaming fraud detection: Kafka + Spark + XGBoost + PostgreSQL**

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![Apache Spark](https://img.shields.io/badge/Apache_Spark-3.5-orange?logo=apache-spark)](https://spark.apache.org)
[![Apache Kafka](https://img.shields.io/badge/Apache_Kafka-7.5-black?logo=apache-kafka)](https://kafka.apache.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-red)](https://xgboost.readthedocs.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-blue?logo=mlflow)](https://mlflow.org)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-15-blue?logo=postgresql)](https://postgresql.org)
[![Redis](https://img.shields.io/badge/Redis-7-red?logo=redis)](https://redis.io)
[![Airflow](https://img.shields.io/badge/Airflow-2.8-0077C0?logo=apache-airflow)](https://airflow.apache.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31-FF4B4B?logo=streamlit)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker_Compose-v3.9-blue?logo=docker)](https://docker.com)

*Modeled after fraud detection systems at Stripe, Visa, and PayPal*

</div>

---

## 🏗️ System Architecture

```
  Transaction Generator (Faker + configurable TPS)
              │
              ▼
    ┌─────────────────────┐
    │   Kafka Broker      │  topics: transactions_raw
    │   (Confluent 7.5)   │          transactions_scored
    │   + Schema Registry │          fraud_alerts
    └─────────────────────┘
              │
              ▼
    ┌─────────────────────────────────────────┐
    │   Spark Structured Streaming  (3.5.1)   │
    │                                         │
    │  ┌────────────┐   ┌────────────────┐    │
    │  │  Redis 7   │◄──│ Feature Engine │    │
    │  │  Profile   │   │ (online, 12    │    │
    │  │  Cache     │   │  features)     │    │
    │  └────────────┘   └───────┬────────┘    │
    │                           │             │
    │               ┌──────────▼──────────┐   │
    │               │  XGBoost Classifier  │   │
    │               │  (MLflow Production) │   │
    │               │  ──── or ────        │   │
    │               │  Rule Engine v1      │   │
    │               └──────────┬──────────┘   │
    └──────────────────────────┼──────────────┘
                               │
              ┌────────────────┼────────────────┐
              ▼                ▼                 ▼
      PostgreSQL 15     Kafka (scored)    Kafka (alerts)
    (transactions,             │                 │
    predictions,               └────────────┬────┘
    fraud_alerts)                            ▼
                                    Alert Service
                                  (Slack / Email /
                                   Kafka fanout)
              │
              ▼
    ┌───────────────────────────────────────────┐
    │  Streamlit Dashboard  │  Grafana + Prom   │
    │  (real-time KPIs,     │  (ops metrics,    │
    │   geo-heatmap,        │   Kafka lag,      │
    │   live feed)          │   latency)        │
    └───────────────────────────────────────────┘
              │
              ▼
    ┌──────────────────────┐
    │  Apache Airflow      │
    │  ┌── fraud_pipeline  │ (hourly: DQ, drift, refresh)
    │  ├── model_retrain   │ (daily 02:00: train + promote)
    │  └── data_quality    │
    └──────────────────────┘
              │
              ▼
    MLflow Model Registry (experiment tracking + champion/challenger)
```

---

## ✨ Key Features

| Feature | Implementation |
|---|---|
| **High-throughput ingestion** | 20–200+ TPS via token-bucket rate-limited Kafka producer |
| **Fraud pattern injection** | 5 real-world patterns: large amount, high velocity, impossible travel, new device, risky merchant |
| **Feature engineering** | 12 features: velocity, amount deviation, cyclic time encoding, Haversine distance, impossible-travel flag |
| **ML model** | XGBoost in sklearn Pipeline, 5-fold CV, AUC-ROC ≥ 0.97 |
| **Model registry** | MLflow champion/challenger promotion — auto-promotes if AUC improves |
| **Rule engine fallback** | 8 deterministic rules — interpretable, regulatory-compliant |
| **Stream processing** | Spark Structured Streaming with 10-min event-time watermark |
| **User profile cache** | Redis EMA avg-amount, rolling velocity, device fingerprint set |
| **Multi-channel alerts** | Kafka → Slack → Email fanout with Redis dedup |
| **Idempotency** | PostgreSQL `ON CONFLICT DO NOTHING` + Redis dedup keys |
| **Orchestration** | Airflow: hourly DQ + drift, daily model retrain |
| **Observability** | Prometheus metrics + Grafana dashboards |
| **Real-time dashboard** | Streamlit: KPI cards, geo-scatter map, fraud rate chart |
| **Fully reproducible** | Single `make up` starts the entire stack (Docker Compose) |

---

## 🚀 Quickstart

### Prerequisites

- Docker Desktop (4GB+ RAM allocated)
- Python 3.11+
- `make`

### 1. Clone & configure

```bash
git clone https://github.com/yourname/fraud-detection-pipeline.git
cd fraud-detection-pipeline
cp .env.example .env
# Edit .env — set Slack webhook URL and SMTP credentials if desired
```

### 2. Start the full stack

```bash
make up
# Starts: Kafka, Spark, PostgreSQL, Redis, MLflow, Airflow, Grafana, Prometheus
```

### 3. Train the model

```bash
# Install Python deps first
pip install -r requirements.txt

make train
# → Trains XGBoost, logs to MLflow http://localhost:5001
# → Promotes to Production if AUC > current champion
```

### 4. Start generating transactions

```bash
make generate          # 20 TPS, 10% fraud injection
# or
make generate-fast     # 200 TPS (load test)
# or
make fraud-burst       # 100% fraud for 60s (verify alerting)
```

### 5. Submit Spark streaming job

```bash
make spark-submit
# Reads from transactions_raw, scores, writes to scored + alerts topics
```

### 6. Open the dashboard

```bash
make dashboard         # http://localhost:8501
```

### Service URLs

| Service | URL | Credentials |
|---|---|---|
| Streamlit Dashboard | http://localhost:8501 | — |
| Kafka UI | http://localhost:8090 | — |
| Spark Master UI | http://localhost:8085 | — |
| MLflow | http://localhost:5001 | — |
| Airflow | http://localhost:8080 | airflow / airflow |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 | — |

---

## 🧪 Testing

```bash
# Unit tests only (no Docker required)
make test-unit

# All tests with coverage
make test

# Expected output
# tests/unit/test_fraud_rules.py      ::  13 passed
# tests/unit/test_feature_engineering.py :: 15 passed
# tests/unit/test_schemas.py          ::  12 passed
```

---

## 📂 Project Structure

```
fraud-detection-pipeline/
├── data_generator/        # Kafka producer + fraud pattern injectors
│   ├── producer.py        # Token-bucket rate limiter, CLI interface
│   ├── schemas.py         # Pydantic v2 transaction schemas
│   ├── geolocation.py     # Haversine + impossible-travel detection
│   └── config.py          # Pydantic-settings env config
├── models/                # ML training & inference
│   ├── train_model.py     # XGBoost + MLflow + champion/challenger
│   ├── feature_engineering.py  # sklearn pipeline (batch + online)
│   ├── fraud_rules.py     # Deterministic rule engine (8 rules)
│   └── model_registry.py  # MLflow Model Registry helpers
├── spark_streaming/       # Spark Structured Streaming job
│   ├── fraud_detection.py # Main streaming job (Kafka → PG)
│   ├── redis_cache.py     # User profile EMA + dedup
│   └── postgres_sink.py   # foreachBatch idempotent writer
├── alert_service/         # Fraud alert fanout
│   ├── alerter.py         # Consumer loop + dispatching
│   ├── slack_notifier.py  # Rich Slack blocks
│   └── email_notifier.py  # HTML email (HIGH/CRITICAL only)
├── airflow/dags/          # Airflow orchestration
│   ├── fraud_pipeline_dag.py  # Hourly: health + DQ + drift
│   └── model_retrain_dag.py   # Daily: retrain + promote
├── database/              # PostgreSQL layer
│   ├── schema.sql         # DDL (tables, views, materialized view)
│   └── models.py          # SQLAlchemy ORM models
├── dashboard/             # Streamlit real-time UI
│   └── streamlit_app.py   # KPI cards, live feed, geo-heatmap
├── monitoring/            # Observability
│   └── prometheus_metrics.py  # Custom counters, histograms, gauges
├── docker/                # Docker Compose + service configs
│   ├── docker-compose.yml
│   ├── spark/Dockerfile
│   └── airflow/Dockerfile
├── tests/                 # pytest test suite
│   ├── unit/              # No Docker required
│   └── integration/       # Requires live services
├── Makefile               # Dev shortcuts
├── requirements.txt
└── pyproject.toml
```

---

## 🧠 ML Model Details

| Parameter | Value |
|---|---|
| Algorithm | XGBoost (`tree_method=hist`) |
| Features | 12 (velocity, amount, time cyclic, geo, device, merchant risk) |
| Class imbalance | `scale_pos_weight=7` |
| Validation | 5-fold StratifiedKFold CV |
| Target AUC-ROC | ≥ 0.97 |
| Target Precision | ≥ 0.85 |
| Target Recall | ≥ 0.80 |
| Tracking | MLflow experiments |
| Deployment | MLflow Model Registry + champion/challenger |

**Train-serve skew prevention:** The same `FraudFeaturePipeline` class is used at training time (as an sklearn transformer) and at inference time (in the Spark streaming job). This eliminates the #1 operational failure mode in production ML.

---

## 🌍 Fraud Detection Capabilities

| Pattern | Detection Method |
|---|---|
| Large amount anomaly | Amount > 5× user EMA → score += 0.35-0.40 |
| Transaction velocity | > 5 txns in 10-min window → score += 0.20-0.35 |
| Impossible travel | London → Tokyo in 5 min (Haversine + time) → score += 0.50 |
| New device fingerprint | Redis device set lookup → score += 0.20 |
| High-risk merchant | ATM, luxury goods, unknown category → score += 0.15 |
| Night-time transactions | Cyclic hour encoding → model feature |
| Geographic anomaly | Distance from home city (km) → model feature |

---

## 🏢 Production Considerations

This project is architected to be **production-ready**:

- **Exactly-once semantics**: foreachBatch + ON CONFLICT DO NOTHING
- **Late data handling**: 10-minute Spark watermark
- **Schema evolution**: Confluent Schema Registry (Avro-compatible)
- **Fault tolerance**: Kafka message durability + Spark checkpointing
- **Observability**: Prometheus metrics for all hot paths + Grafana
- **Operational hygiene**: Health checks on every Docker service
- **Data freshness**: Materialized view refreshed hourly by Airflow
- **Model governance**: MLflow registry with staged promotion
- **Security**: Secrets via environment variables (.env), never hardcoded

---

## 📊 Sample Output

```json
{
  "transaction_id": "TX3A9F2C8E1D4B",
  "user_id": "U001823",
  "amount": 4892.50,
  "merchant": "Global Electronics Hub",
  "location": "Lagos, NG",
  "timestamp": "2026-03-08T21:08:46Z",
  "fraud_probability": 0.9731,
  "risk_level": "CRITICAL",
  "model_version": "mlflow:Production",
  "features": {
    "amount_log": 8.496,
    "amount_vs_avg_ratio": 18.4,
    "velocity_10min": 8,
    "device_is_new": 1.0,
    "impossible_travel_flag": 1.0,
    "merchant_risk_score": 0.45
  }
}
```

---

## 📜 License

MIT License — see [LICENSE](LICENSE)

---

<div align="center">
Built with ❤️ as a showcase of production data engineering practices.
</div>
