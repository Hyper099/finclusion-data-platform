# FinClusion: Alternative Credit Scoring Data Platform

An end-to-end big-data pipeline that scores the creditworthiness of **underbanked users** from alternative data (UPI activity, bill-payment timeliness, mobile recharges, savings and spending behaviour) instead of a credit history.

**Live demo:** https://jayneel-finclusion.streamlit.app (single and batch scoring, portfolio insights, captured Spark DAG run)

[![CI](https://github.com/Hyper099/finclusion-data-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Hyper099/finclusion-data-platform/actions/workflows/ci.yml)

> Team project for the Big Data Analytics course at PDEU (April 2026). The dataset is **synthetic** (5,000 users, fixed seed) because real credit data is private. The focus of the project is the **data platform**, not model accuracy.

---

## Architecture

```
                     ┌──────────────────── Docker Compose ─────────────────────┐
 generate_data.py    │  HDFS NameNode + DataNode        Spark 3.5 master + worker │
 (synthetic CSV) ───►│  /data/raw  ──────────────────►  PySpark ETL              │
                     │                                   - clean & validate       │
                     │  /data/processed ◄─────────────   - engineer features      │
                     │  (Parquet / CSV)                  - aggregate segments     │
                     └──────────────┬────────────────────────────────────────────┘
                                    │ warehouse copy (S3-style layout)
                                    ▼
                    train_model.py: Logistic Regression / Random Forest / XGBoost
                    (best by F1, saved with joblib)
                                    │
                    ┌───────────────┴────────────────┐
                    ▼                                ▼
          FastAPI  /predict  /spark/run       Streamlit dashboard
          (SQLite audit log of predictions)   (scoring, batch CSV, insights,
                                               Spark DAG + HDFS page)
```

| Layer | Technology | Where |
|---|---|---|
| Storage | HDFS 3.2 (NameNode + DataNode), S3-style warehouse layout | `docker-compose.spark-hdfs.yml`, `data/warehouse/` |
| Processing | PySpark 3.5 on a Spark master/worker cluster | `data/pyspark_pipeline.py`, `spark_jobs/` |
| Observability | Spark UI, DAG/HDFS inspection scripts, captured job log | `scripts/dag_inspect_hdfs.py`, `logs/dag_hdfs_output.txt` |
| Modelling | scikit-learn pipelines + XGBoost | `models/train_model.py` |
| Serving | FastAPI (validated with Pydantic) + SQLite prediction log | `api/` |
| UI | Streamlit | `dashboard/` |

## Features and target

| Group | Columns |
|---|---|
| Transactions | `monthly_upi_transactions`, `avg_transaction_amount`, `bill_payment_timeliness`, `mobile_recharge_frequency` |
| Demographics | `age`, `location_type`, `income`, `occupation` |
| Behaviour | `savings_ratio`, `spending_ratio`, `payment_delay_days` |
| Engineered in Spark | `digital_activity_score`, `financial_discipline_score`, `is_underbanked` |
| Target | `loan_repaid` (0/1) |

Risk score = repayment probability × 100. Bands: **0–40 High**, **40–70 Medium**, **70–100 Low** risk.

The engineered features are computed by PySpark in batch and by `models/predict.add_derived_features` online. A test checks that both give identical values on the Spark output.

## Results

| Model | Accuracy | F1 |
|---|---|---|
| **Logistic Regression** (selected) | 0.596 | 0.591 |
| Random Forest | 0.591 | 0.564 |
| XGBoost | 0.576 | 0.538 |

These are modest on purpose: the synthetic generator adds heavy noise to the repayment label. The numbers are reported as they are, not tuned to look good.

## Run it

**Hosted-demo mode (no Docker):** the dashboard scores in-process when the API is not running.

```bash
pip install -r requirements.txt
python -m models.train_model          # train on the Spark output that ships in data/warehouse/
streamlit run dashboard/app.py
pytest -q tests
```

**Full platform (Windows, Docker Desktop):** HDFS + Spark cluster, Spark job, API and dashboard.

```powershell
powershell -ExecutionPolicy Bypass -File .\start_project.ps1
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| FastAPI (Swagger) | http://localhost:8000/docs |
| HDFS NameNode UI | http://localhost:9870 |
| Spark master UI | http://localhost:8080 |
| Spark job UI (while running) | http://localhost:4040/jobs |

Step by step:

```bash
python -m data.generate_data --rows 5000 --seed 42
docker compose -f docker-compose.spark-hdfs.yml up -d        # HDFS + Spark
python -m data.pyspark_pipeline --input data/raw/financial_inclusion_data.csv \
                                --output data/processed/financial_inclusion_features.csv
python -m models.train_model
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run dashboard/app.py
```

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Liveness |
| POST | `/predict` | Score one user → probability, risk score, risk band |
| POST | `/spark/run` | Start the observable PySpark job (Spark UI on :4040) |
| GET | `/spark/status` | Job state (`idle / running / completed / failed`) and outputs |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"monthly_upi_transactions":12,"avg_transaction_amount":900,"bill_payment_timeliness":0.82,"mobile_recharge_frequency":7,"age":30,"location_type":"urban","income":38000,"occupation":"small_business","savings_ratio":0.24,"spending_ratio":0.68,"payment_delay_days":4}'
```

## Tests and CI

`tests/test_scoring.py` covers the risk bands, probability clipping, **Spark ETL vs online feature parity**, API vs in-process scoring agreement, and input validation. GitHub Actions runs them on every push.
