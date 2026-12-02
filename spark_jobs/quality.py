"""Data-quality rules for the raw alternative-data feed.

Each rule is a Spark Column that is true when a row passes. Rows that fail any
rule are quarantined (with the names of the rules they failed) instead of being
silently "fixed", and the whole run fails if too many rows are bad, so a broken
upstream export can never reach the warehouse or the model.

Rules only use built-in Column expressions (no Python UDFs), so they run in the
JVM on every executor and need no Python code on the workers.
"""
from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

OCCUPATIONS = ["farmer", "driver", "small_business", "teacher", "nurse", "gig_worker", "artisan", "student"]
LOCATIONS = ["urban", "rural"]

# Explicit schema: no inferSchema pass over the data, and a value that does not
# parse becomes null, which the rules below then catch.
RAW_SCHEMA = StructType([
    StructField("monthly_upi_transactions", IntegerType()),
    StructField("avg_transaction_amount", DoubleType()),
    StructField("bill_payment_timeliness", DoubleType()),
    StructField("mobile_recharge_frequency", IntegerType()),
    StructField("age", IntegerType()),
    StructField("location_type", StringType()),
    StructField("income", DoubleType()),
    StructField("occupation", StringType()),
    StructField("savings_ratio", DoubleType()),
    StructField("spending_ratio", DoubleType()),
    StructField("payment_delay_days", IntegerType()),
    StructField("loan_repaid", IntegerType()),
])
REQUIRED_COLUMNS = [f.name for f in RAW_SCHEMA.fields]


def _between(name: str, low: float, high: float) -> Column:
    c = F.col(name)
    return c.isNotNull() & (c >= low) & (c <= high)


def rules() -> dict[str, Column]:
    """Rule name -> Column that is true when the row passes."""
    return {
        "age_18_to_100": _between("age", 18, 100),
        "location_known": F.col("location_type").isin(LOCATIONS),
        "occupation_known": F.col("occupation").isin(OCCUPATIONS),
        "upi_transactions_non_negative": _between("monthly_upi_transactions", 0, 10_000),
        "transaction_amount_positive": _between("avg_transaction_amount", 0.01, 1_000_000),
        "bill_timeliness_0_to_1": _between("bill_payment_timeliness", 0, 1),
        "recharge_frequency_non_negative": _between("mobile_recharge_frequency", 0, 100),
        "savings_ratio_0_to_1": _between("savings_ratio", 0, 1),
        "spending_ratio_0_to_2": _between("spending_ratio", 0, 2),
        "payment_delay_non_negative": _between("payment_delay_days", 0, 365),
        "label_is_0_or_1": F.col("loan_repaid").isin(0, 1),
        # Missing income is expected (about 1% of rows) and imputed later; a present value must be positive.
        "income_missing_or_positive": F.col("income").isNull() | (F.col("income") > 0),
    }


def missing_columns(columns: list[str]) -> list[str]:
    return [c for c in REQUIRED_COLUMNS if c not in columns]


def tag_failures(df: DataFrame) -> DataFrame:
    """Add `failed_rules`: the names of the rules a row fails (empty array if it passes)."""
    failed = [F.when(~F.coalesce(rule, F.lit(False)), F.lit(name)) for name, rule in rules().items()]
    return df.withColumn("failed_rules", F.filter(F.array(*failed), lambda x: x.isNotNull()))


def failure_counts(tagged: DataFrame) -> dict[str, int]:
    """Rows failing each rule (a row can fail several), computed in one pass."""
    row = tagged.select(
        *[F.sum(F.array_contains("failed_rules", name).cast("int")).alias(name) for name in rules()]
    ).first()
    return {name: int(row[name] or 0) for name in rules()}
