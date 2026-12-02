# ETL runs on the Docker Spark cluster

Run 2026-12-02T03:36:18Z on one laptop (Docker Desktop): HDFS NameNode + DataNode, Spark 3.5 master and 2 workers (2 cores, 2 GB each); master `spark://fi-spark:7077`, 2 executors. Input is the synthetic generator's CSV on HDFS; output is Parquet partitioned by `location_type` on HDFS. Times are the job's own stage timings (`spark_jobs/etl_job.py`), not including JVM start-up.

| Run | Rows in | CSV | Status | Quarantined | Read + validate | Features + write | Job total | Rows / s | Parquet |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| users_5k | 5,000 | 0.3 MB | succeeded | 0 | 14.3 s | 1.6 s | 16.0 s | 312 | 0.2 MB |
| users_1m | 1,000,000 | 61.8 MB | succeeded | 0 | 17.8 s | 5.7 s | 23.5 s | 42,517 | 26.5 MB |
| users_3m | 3,000,000 | 185.3 MB | succeeded | 0 | 23.8 s | 8.6 s | 32.4 s | 92,507 | 79.2 MB |
| bad_feed_1m | 1,000,000 | 61.8 MB | failed | 20,000 | 19.9 s | 0.0 s | 19.9 s | 50,201 | 0.0 MB |

**Quality gate:** `bad_feed_1m` has 2% of rows broken on purpose (negative age, unknown location, ratios out of range, label 2, unparsable amount). The job quarantined 20,000 rows, stopped with exit code 1 and wrote nothing to the warehouse: "2.00% of rows failed quality checks (limit 1.00%); nothing written to the warehouse".

Rows failing each rule: `age_18_to_100` 3,334, `location_known` 3,334, `transaction_amount_positive` 3,333, `bill_timeliness_0_to_1` 3,333, `savings_ratio_0_to_1` 3,333, `label_is_0_or_1` 3,333
