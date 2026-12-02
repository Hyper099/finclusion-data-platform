"""Streamlit page: ETL runs on the Spark cluster, the quality gate, and the captured DAG output."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import LOG_DIR

DAG_LOG_PATH = LOG_DIR / "dag_hdfs_output.txt"
REPORTS_DIR = LOG_DIR / "etl_reports"

st.set_page_config(page_title="Spark cluster and HDFS", layout="wide")

with st.sidebar:
    st.page_link("app.py", label="Overview")
    st.page_link("pages/1_DAG_and_HDFS.py", label="Spark cluster and HDFS")
st.title("Spark cluster and HDFS")
st.caption(
    "Reports from spark_jobs/etl_job.py submitted to the Docker Compose cluster (HDFS NameNode + DataNode, "
    "Spark 3.5 master and 2 workers) by scripts/run_cluster_benchmark.py. The hosted demo shows the saved reports; "
    "the cluster itself runs locally."
)

reports = [json.loads(p.read_text()) for p in sorted(REPORTS_DIR.glob("*.json"))] if REPORTS_DIR.exists() else []
if reports:
    reports.sort(key=lambda r: (r["expected"] == "failed", r["rows_in"]))
    table = pd.DataFrame(
        {
            "Run": [Path(r["input"]).stem for r in reports],
            "Rows in": [r["rows_in"] for r in reports],
            "CSV (MB)": [r.get("csv_mb") for r in reports],
            "Status": [r["status"] for r in reports],
            "Quarantined rows": [r.get("rows_quarantined", 0) for r in reports],
            "Job time (s)": [r.get("total_s") for r in reports],
            "Rows per second": [round(r["rows_in"] / r["total_s"]) if r.get("total_s") else None for r in reports],
            "Parquet on HDFS (MB)": [r.get("warehouse_mb") for r in reports],
        }
    )
    st.subheader("ETL runs")
    st.dataframe(table, hide_index=True, use_container_width=True)
    master = reports[0].get("master", "")
    st.caption(f"Master {master}, {reports[0].get('executors')} executors. Stage timings per run are in logs/etl_reports/.")

    bad = next((r for r in reports if r["status"] == "failed"), None)
    if bad:
        st.subheader("Quality gate")
        st.markdown(
            f"A feed with 2% of rows broken on purpose was **stopped**: {bad['rows_quarantined']:,} rows were "
            f"quarantined with the rules they failed, the job exited with code {bad.get('exit_code', 1)}, and "
            "nothing was written to the warehouse."
        )
        st.dataframe(
            pd.DataFrame(
                [{"Rule": k, "Rows failing it": v} for k, v in bad.get("failed_rule_counts", {}).items()]
            ),
            hide_index=True,
        )
else:
    st.info("No cluster run reports yet. Run scripts/run_cluster_benchmark.py with the cluster up.")

st.subheader("Captured DAG output")


def _sanitize_output(raw: str) -> str:
    """Remove common PowerShell wrapper lines from captured native command output."""
    cleaned = []
    skip_prefixes = (
        "at line:",
        "+ ...",
        "+ categoryinfo",
        "+ fullyqualifiederrorid",
    )
    for line in raw.splitlines():
        l = line.strip().lower()
        if any(l.startswith(prefix) for prefix in skip_prefixes):
            continue
        if line.startswith("docker : ") and "failed to connect to the docker api" not in l:
            # Keep Spark log lines that can be prefixed with 'docker : ' by PowerShell.
            cleaned.append(line.replace("docker : ", "", 1))
            continue
        cleaned.append(line)
    return "\n".join(cleaned)

if DAG_LOG_PATH.exists():
    raw_content = DAG_LOG_PATH.read_text(encoding="utf-8", errors="ignore")
    content = _sanitize_output(raw_content)

    st.success(f"Loaded DAG output from {DAG_LOG_PATH}")

    if "failed to connect to the docker API" in content.lower():
        st.error("Docker is not running. Start Docker Desktop and regenerate the DAG output.")

    with st.expander("Show full Spark output", expanded=False):
        st.code(content, language="text")

    st.subheader("Extracted DAG/Plan Lines")
    extracted = []
    for line in content.splitlines():
        lowered = line.lower()
        if (
            "physical plan" in lowered
            or "rdd lineage" in lowered
            or "filescan" in lowered
            or "hdfs://" in lowered
            or line.strip().startswith("(1) MapPartitionsRDD")
        ):
            extracted.append(line)

    if extracted:
        st.code("\n".join(extracted[:250]), language="text")
    else:
        st.info("No DAG-specific lines found yet in the output file.")
else:
    st.warning("DAG output file not found yet.")
    st.markdown(
        "Run this command and refresh the page:\n"
        "`docker exec fi-spark /opt/spark/bin/spark-submit --master spark://fi-spark:7077 "
        "--conf spark.hadoop.fs.defaultFS=hdfs://namenode:8020 "
        "/app/scripts/dag_inspect_hdfs.py > logs/dag_hdfs_output.txt 2>&1`"
    )

st.markdown("[Back to Main Dashboard](../)")
