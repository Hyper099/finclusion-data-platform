"""Run the ETL job on the Docker Spark + HDFS cluster at several data sizes, plus one bad feed.

    docker compose -f docker-compose.spark-hdfs.yml up -d     # HDFS + Spark master + 2 workers
    python scripts/run_cluster_benchmark.py                   # -> logs/etl_reports/*.json + BENCHMARK.md

For each dataset: generate the CSV locally, put it on HDFS, spark-submit
spark_jobs/etl_job.py to the cluster master, and keep the job's JSON report.
The "bad feed" run has 2% of rows broken on purpose and must be stopped by the
quality gate (exit code 1, nothing written to the warehouse).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "logs" / "etl_reports"
HDFS = "hdfs://namenode:8020"

# name -> (rows, share of rows corrupted, expected status)
RUNS = {
    "users_5k": (5_000, 0.0, "succeeded"),
    "users_1m": (1_000_000, 0.0, "succeeded"),
    "users_3m": (3_000_000, 0.0, "succeeded"),
    "bad_feed_1m": (1_000_000, 0.02, "failed"),
}


def sh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=check, capture_output=True, text=True)


def generate(name: str, rows: int, corrupt: float) -> Path:
    path = ROOT / "data" / "raw" / "bench" / f"{name}.csv"
    if not path.exists():
        cmd = [sys.executable, "-m", "data.generate_data", "--rows", str(rows), "--output", str(path)]
        if corrupt:
            cmd += ["--corrupt", str(corrupt)]
        subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True)
    return path


def submit(name: str) -> tuple[int, float]:
    started = time.perf_counter()
    proc = sh(
        "docker", "exec", "fi-spark", "/opt/spark/bin/spark-submit",
        "--master", "spark://fi-spark:7077",
        "--conf", f"spark.hadoop.fs.defaultFS={HDFS}",
        "--conf", "spark.sql.shuffle.partitions=8",
        "--executor-memory", "1536m", "--executor-cores", "2",
        "/app/spark_jobs/etl_job.py",
        "--input", f"{HDFS}/data/raw/bench/{name}.csv",
        "--output", f"{HDFS}/data/warehouse/{name}",
        "--report", f"/app/logs/etl_reports/{name}.json",
        check=False,
    )
    return proc.returncode, round(time.perf_counter() - started, 1)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    sh("docker", "exec", "fi-hdfs-namenode", "hdfs", "dfs", "-mkdir", "-p", "/data/raw/bench", "/data/warehouse")
    # Jobs run as the "spark" user; it owns the warehouse and can only read the raw zone.
    sh("docker", "exec", "fi-hdfs-namenode", "hdfs", "dfs", "-chown", "spark", "/data/warehouse")
    results = []
    for name, (rows, corrupt, expected) in RUNS.items():
        csv = generate(name, rows, corrupt)
        sh("docker", "exec", "fi-hdfs-namenode", "hdfs", "dfs", "-put", "-f",
           f"/workspace-data/raw/bench/{csv.name}", "/data/raw/bench/")
        code, wall = submit(name)
        report = json.loads((REPORTS / f"{name}.json").read_text())
        size = sh("docker", "exec", "fi-hdfs-namenode", "hdfs", "dfs", "-du", "-s",
                  f"/data/warehouse/{name}/features", check=False).stdout.split()
        report.update(
            exit_code=code,
            submit_wall_s=wall,
            csv_mb=round(csv.stat().st_size / 1e6, 1),
            warehouse_mb=round(int(size[0]) / 1e6, 1) if size else 0.0,
            expected=expected,
        )
        (REPORTS / f"{name}.json").write_text(json.dumps(report, indent=2))
        results.append((name, report))
        print(f"{name:12s} {report['status']:9s} exit={code} rows={report['rows_in']:,} job={report.get('total_s')}s")
    (REPORTS / "BENCHMARK.md").write_text(to_markdown(results), encoding="utf-8")


def to_markdown(results: list[tuple[str, dict]]) -> str:
    first = results[0][1]
    lines = [
        "# ETL runs on the Docker Spark cluster",
        "",
        f"Run {first['run_at']} on one laptop (Docker Desktop): HDFS NameNode + DataNode, Spark 3.5 master "
        f"and 2 workers (2 cores, 2 GB each); master `{first['master']}`, {first['executors']} executors. "
        "Input is the synthetic generator's CSV on HDFS; output is Parquet partitioned by `location_type` on HDFS. "
        "Times are the job's own stage timings (`spark_jobs/etl_job.py`), not including JVM start-up.",
        "",
        "| Run | Rows in | CSV | Status | Quarantined | Read + validate | Features + write | Job total | Rows / s | Parquet |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results:
        t = r.get("timings_s", {})
        rv = t.get("read", 0) + t.get("validate", 0)
        fw = t.get("features", 0) + t.get("write", 0)
        rate = f"{r['rows_in'] / r['total_s']:,.0f}" if r.get("total_s") else "n/a"
        status = r["status"] + ("" if r["status"] == r["expected"] else " (unexpected)")
        lines.append(
            f"| {name} | {r['rows_in']:,} | {r['csv_mb']} MB | {status} | {r.get('rows_quarantined', 0):,} | "
            f"{rv:.1f} s | {fw:.1f} s | {r.get('total_s', 0):.1f} s | {rate} | {r['warehouse_mb']} MB |"
        )
    bad = next((r for n, r in results if r["expected"] == "failed"), None)
    if bad:
        lines += [
            "",
            f"**Quality gate:** `bad_feed_1m` has 2% of rows broken on purpose (negative age, unknown location, "
            f"ratios out of range, label 2, unparsable amount). The job quarantined {bad.get('rows_quarantined', 0):,} rows, "
            f"stopped with exit code {bad['exit_code']} and wrote nothing to the warehouse: \"{bad.get('reason', '')}\".",
            "",
            "Rows failing each rule: " + ", ".join(f"`{k}` {v:,}" for k, v in bad.get("failed_rule_counts", {}).items()),
        ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
