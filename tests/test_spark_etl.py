"""Tests for the cluster ETL job and its data-quality gate, on a local Spark session."""
from __future__ import annotations

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
from pyspark.sql import SparkSession  # noqa: E402

from data.generate_data import corrupt_rows, generate_dataset  # noqa: E402
from models.predict import add_derived_features  # noqa: E402
from spark_jobs.etl_job import add_features, run  # noqa: E402
from spark_jobs.quality import RAW_SCHEMA, missing_columns, rules, tag_failures  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    try:
        session = (
            SparkSession.builder.master("local[2]")
            .appName("finclusion-tests")
            .config("spark.sql.shuffle.partitions", "2")
            .config("spark.ui.enabled", "false")
            .getOrCreate()
        )
    except Exception as err:  # no Java / Hadoop on this machine
        pytest.skip(f"Spark is not available here: {err}")
    yield session
    session.stop()


def _write_csv(df: pd.DataFrame, tmp_path, name: str) -> str:
    path = tmp_path / f"{name}.csv"
    df.to_csv(path, index=False)
    return str(path)


def _good_row(**overrides) -> dict:
    row = generate_dataset(num_rows=1, seed=1).iloc[0].to_dict()
    row["income"] = 30000.0
    row.update(overrides)
    return row


def test_missing_columns_are_reported():
    assert missing_columns(["age", "income"])[:2] == ["monthly_upi_transactions", "avg_transaction_amount"]
    assert missing_columns([f.name for f in RAW_SCHEMA.fields]) == []


@pytest.mark.parametrize(
    ("override", "rule"),
    [
        ({"age": -5}, "age_18_to_100"),
        ({"location_type": "unknown"}, "location_known"),
        ({"occupation": "astronaut"}, "occupation_known"),
        ({"bill_payment_timeliness": 1.7}, "bill_timeliness_0_to_1"),
        ({"savings_ratio": -0.3}, "savings_ratio_0_to_1"),
        ({"loan_repaid": 2}, "label_is_0_or_1"),
        ({"income": -100.0}, "income_missing_or_positive"),
    ],
)
def test_each_rule_catches_its_fault(spark, tmp_path, override, rule):
    df = pd.DataFrame([_good_row(), _good_row(**override)])
    raw = spark.read.option("header", True).schema(RAW_SCHEMA).csv(_write_csv(df, tmp_path, rule))
    failed = [r["failed_rules"] for r in tag_failures(raw).collect()]
    assert failed[0] == []
    assert failed[1] == [rule]


def test_missing_income_passes_and_unparsable_amount_fails(spark, tmp_path):
    df = pd.DataFrame([_good_row(income=None), _good_row(avg_transaction_amount="n/a")])
    raw = spark.read.option("header", True).schema(RAW_SCHEMA).csv(_write_csv(df, tmp_path, "parse"))
    failed = [r["failed_rules"] for r in tag_failures(raw).collect()]
    assert failed == [[], ["transaction_amount_positive"]]
    assert len(rules()) == 12


def test_clean_feed_is_written_partitioned(spark, tmp_path):
    csv = _write_csv(generate_dataset(num_rows=500, seed=3), tmp_path, "clean")
    report = run(spark, csv, str(tmp_path / "out"), max_invalid=0.01)
    assert report["status"] == "succeeded"
    assert report["rows_in"] == report["rows_valid"] == 500
    features = spark.read.parquet(str(tmp_path / "out" / "features"))
    assert features.count() == 500
    assert features.filter("income IS NULL").count() == 0  # imputed
    assert {p.name for p in (tmp_path / "out" / "features").iterdir() if p.is_dir()} == {
        "location_type=urban", "location_type=rural"
    }


def test_bad_feed_is_stopped_by_the_quality_gate(spark, tmp_path):
    bad = corrupt_rows(generate_dataset(num_rows=1000, seed=4), fraction=0.05)
    report = run(spark, _write_csv(bad, tmp_path, "bad"), str(tmp_path / "out"), max_invalid=0.01)
    assert report["status"] == "failed"
    assert report["rows_quarantined"] == 50
    assert not (tmp_path / "out" / "features").exists()
    assert spark.read.parquet(str(tmp_path / "out" / "quarantine")).count() == 50


def test_spark_features_match_the_online_scoring_features(spark, tmp_path):
    df = generate_dataset(num_rows=200, seed=5).dropna()
    raw = spark.read.option("header", True).schema(RAW_SCHEMA).csv(_write_csv(df, tmp_path, "parity"))
    batch = add_features(raw).toPandas()
    online = pd.DataFrame([add_derived_features(row) for row in df.to_dict("records")])
    for col in ("digital_activity_score", "financial_discipline_score", "is_underbanked"):
        pd.testing.assert_series_equal(batch[col], online[col], check_names=False, check_dtype=False, atol=1e-9)
