"""Cluster ETL job: raw CSV on HDFS -> quality gate -> features -> partitioned Parquet on HDFS.

    spark-submit --master spark://fi-spark:7077 spark_jobs/etl_job.py \
        --input  hdfs://namenode:8020/data/raw/users_1m.csv \
        --output hdfs://namenode:8020/data/warehouse/run_1m \
        --report logs/etl_reports/run_1m.json

Stages
1. read     explicit schema (values that do not parse become null)
2. validate every row against spark_jobs/quality.py; failing rows go to <output>/quarantine
            with the rules they failed. If more than --max-invalid of the rows fail, the run
            stops with exit code 1 and nothing is written to <output>/features.
3. features impute missing income with the median of valid rows, add the engineered
            features used by the model (same formulas as models/predict.add_derived_features)
4. write    Parquet partitioned by location_type to <output>/features

The master is taken from spark-submit (it is not hard-coded), so the same file runs
on the Docker cluster or locally with --master local[*]. A JSON report with row counts,
per-rule failures, per-stage timings and the executors used is written for every run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spark_jobs.quality import RAW_SCHEMA, failure_counts, missing_columns, tag_failures  # noqa: E402


def add_features(df):
    return (
        df.withColumn("digital_activity_score", F.col("monthly_upi_transactions") * F.col("avg_transaction_amount") / 1000.0)
        .withColumn("financial_discipline_score", (F.col("bill_payment_timeliness") + F.col("savings_ratio")) / 2.0)
        .withColumn("is_underbanked", F.when(F.col("monthly_upi_transactions") < 8, 1).otherwise(0))
    )


def run(spark: SparkSession, input_path: str, output_path: str, max_invalid: float) -> dict:
    timings: dict[str, float] = {}
    started = time.perf_counter()

    def lap(stage: str, t0: float) -> float:
        now = time.perf_counter()
        timings[stage] = round(now - t0, 2)
        return now

    t = time.perf_counter()
    header = spark.read.option("header", True).csv(input_path).columns
    missing = missing_columns(header)
    if missing:
        return {"status": "failed", "reason": f"missing columns: {missing}", "rows_in": 0, "timings_s": timings}
    raw = spark.read.option("header", True).option("mode", "PERMISSIVE").schema(RAW_SCHEMA).csv(input_path)
    tagged = tag_failures(raw).cache()
    rows_in = tagged.count()
    t = lap("read", t)

    per_rule = failure_counts(tagged)
    invalid = tagged.filter(F.size("failed_rules") > 0)
    rows_invalid = invalid.count()
    invalid.write.mode("overwrite").parquet(f"{output_path}/quarantine")
    invalid_share = rows_invalid / rows_in if rows_in else 1.0
    t = lap("validate", t)

    report = {
        "rows_in": rows_in,
        "rows_valid": rows_in - rows_invalid,
        "rows_quarantined": rows_invalid,
        "invalid_share": round(invalid_share, 5),
        "max_invalid": max_invalid,
        "failed_rule_counts": {k: v for k, v in per_rule.items() if v},
    }
    if invalid_share > max_invalid:
        report.update(
            status="failed",
            reason=f"{invalid_share:.2%} of rows failed quality checks (limit {max_invalid:.2%}); "
            "nothing written to the warehouse",
        )
    else:
        valid = tagged.filter(F.size("failed_rules") == 0).drop("failed_rules")
        median_income = valid.approxQuantile("income", [0.5], 0.001)[0]
        features = add_features(valid.fillna({"income": median_income}))
        t = lap("features", t)
        features.write.mode("overwrite").partitionBy("location_type").parquet(f"{output_path}/features")
        t = lap("write", t)
        report.update(status="succeeded", median_income_imputed=round(median_income, 2))

    tagged.unpersist()
    sc = spark.sparkContext
    executors = sc._jsc.sc().getExecutorMemoryStatus().size() - 1  # minus the driver
    report.update(
        timings_s=timings,
        total_s=round(time.perf_counter() - started, 2),
        master=sc.master,
        executors=max(executors, 0),
        default_parallelism=sc.defaultParallelism,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True, help="local path for the JSON run report")
    parser.add_argument("--max-invalid", type=float, default=0.01, help="largest allowed share of bad rows")
    args = parser.parse_args()

    spark = SparkSession.builder.appName("FinClusionETL").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    report = {
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input": args.input,
        "output": args.output,
        **run(spark, args.input, args.output, args.max_invalid),
    }
    spark.stop()

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
