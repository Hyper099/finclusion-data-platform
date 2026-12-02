# FinClusion: Alternative Credit Scoring Data Platform

An end-to-end big-data pipeline that scores the creditworthiness of **underbanked users** from alternative data (UPI activity, bill-payment timeliness, mobile recharges, savings and spending behaviour) instead of a credit history.

The ETL runs as a Spark job on a Dockerised cluster (HDFS + Spark master + 2 workers) behind a **data-quality gate**: bad rows are quarantined, and a feed with too many of them is stopped before it reaches the warehouse. Measured on the cluster: **3 million rows in 32 s**, and a feed with 2% broken rows rejected.

**Live demo:** https://jayneel-finclusion.streamlit.app (single and batch scoring, portfolio insights, cluster ETL runs and the quality gate)

[![CI](https://github.com/Hyper099/finclusion-data-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Hyper099/finclusion-data-platform/actions/workflows/ci.yml)

> Team project for the Big Data Analytics course at PDEU (April 2026). The dataset is **synthetic** (5,000 users, fixed seed) because real credit data is private. The focus of the project is the **data platform**, not model accuracy.

---

## Architecture

```
 generate_data.py ──> CSV ──> HDFS /data/raw
                                   │
             ┌─────────────────────┴──── Spark 3.5: master + 2 workers (Docker Compose) ───┐
             │  spark_jobs/etl_job.py                                                        │
             │   1. read with an explicit schema                                             │
             │   2. 12 quality rules ──> failing rows ──> HDFS .../quarantine                │
             │      more than 1% bad? ──> stop, exit 1, warehouse untouched                  │
             │   3. impute income, engineer features                                         │
             │   4. ──> HDFS .../features  (Parquet, partitioned by location_type)           │
             └───────────────────────────────────────────────────────────────────────────────┘
                                   │ same features for the 5,000-row course dataset, as CSV in
                                   │ data/warehouse/ (S3-style layout; built by data/pyspark_pipeline.py)
                                   v
                    train_model.py: Logistic Regression / Random Forest / XGBoost
                    (best by F1, saved with joblib)
                                   │
                   ┌───────────────┴────────────────┐
                   v                                v
         FastAPI  /predict  /spark/run       Streamlit dashboard
         (SQLite audit log of predictions)   (scoring, batch CSV, insights,
                                              cluster runs + quality gate)
```

| Layer | Technology | Where |
|---|---|---|
| Storage | HDFS 3.2 (NameNode + DataNode), S3-style warehouse layout | `docker-compose.spark-hdfs.yml`, `data/warehouse/` |
| Processing | PySpark 3.5 on a Spark master + 2 workers | `spark_jobs/etl_job.py` (cluster), `data/pyspark_pipeline.py` (local) |
| Data quality | 12 rules as Spark column expressions, quarantine + fail-the-run gate | `spark_jobs/quality.py` |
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

## Cluster runs

`scripts/run_cluster_benchmark.py` generates each dataset, puts it on HDFS and submits `spark_jobs/etl_job.py` to `spark://fi-spark:7077`. Run on one laptop with Docker Desktop (2 workers, 2 cores and 2 GB each); full report in [logs/etl_reports/BENCHMARK.md](logs/etl_reports/BENCHMARK.md).

| Run | Rows | CSV | Result | Job time | Rows / s | Parquet |
|---|---:|---:|---|---:|---:|---:|
| users_5k | 5,000 | 0.3 MB | written | 16.0 s | 312 | 0.2 MB |
| users_1m | 1,000,000 | 61.8 MB | written | 23.5 s | 42,517 | 26.5 MB |
| users_3m | 3,000,000 | 185.3 MB | written | 32.4 s | 92,507 | 79.2 MB |
| bad_feed_1m | 1,000,000 | 61.8 MB | **stopped by the quality gate** | 19.9 s | | nothing written |

About 14 s of every run is fixed cost (executors starting, first HDFS reads), which is why 5,000 rows look slow; beyond that, time grows slowly with size. The bad feed has 2% of rows broken on purpose (negative age, unknown location, out-of-range ratios, label 2, an unparsable amount): all 20,000 were quarantined with the rule each failed, and the job exited with code 1 without touching the warehouse.

**Fixed in this version:** the earlier cluster scripts hard-coded `.master("local[*]")`, which overrides `spark-submit --master`, so the "cluster" job actually ran inside the master container and never used a worker. The master now comes from `spark-submit`, and each run report records it and the executors used.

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

**Cluster ETL runs and the quality gate:**

```bash
docker compose -f docker-compose.spark-hdfs.yml up -d      # set SPARK_UI_PORT if 8080 is taken
python scripts/run_cluster_benchmark.py                    # 5k, 1M, 3M rows + a bad feed -> logs/etl_reports/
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

- `tests/test_scoring.py`: risk bands, probability clipping, Spark ETL vs online feature parity, API vs in-process scoring agreement, input validation.
- `tests/test_spark_etl.py` (local Spark session): each quality rule catches its fault, missing income passes and is imputed, an unparsable value is caught, a clean feed is written partitioned, a bad feed is stopped with nothing written, and the cluster job's features match the online scoring features.

21 tests; GitHub Actions runs them on every push (Ubuntu with Java 17).
