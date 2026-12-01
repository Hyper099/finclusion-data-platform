"""Streamlit dashboard for credit risk analytics."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.spark_panel import render_spark_panel
from utils.config import METRICS_PATH, TRAINING_DATA_PATH

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/predict")


@st.cache_data(ttl=60)
def api_online() -> bool:
    """True when the FastAPI service (local Docker stack) is reachable."""
    try:
        return requests.get(API_URL.rsplit("/predict", 1)[0] + "/health", timeout=1).ok
    except requests.RequestException:
        return False


@st.cache_resource
def local_service():
    from models.predict import CreditScoringService
    return CreditScoringService()


def score(payload: dict) -> dict:
    """Score through the FastAPI service when it runs, otherwise in-process (hosted demo)."""
    if API_ONLINE:
        response = requests.post(API_URL, json=payload, timeout=5)
        response.raise_for_status()
        return response.json()
    return local_service().predict(payload)

st.set_page_config(page_title="FinClusion | Credit Scoring Data Platform", page_icon="📊", layout="wide")
st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&display=swap');
            html, body, [class*="css"]  {
                font-family: 'Manrope', sans-serif;
            }
            .top-card {
                border: 1px solid #d9e2ec;
                border-radius: 16px;
                padding: 1rem 1.25rem;
                background: linear-gradient(145deg, #f7fbff, #ffffff);
            }
            .section-card {
                border: 1px solid #e8eef5;
                border-radius: 14px;
                padding: 1rem;
                background: #ffffff;
            }
        </style>
        """,
        unsafe_allow_html=True,
)

st.markdown('<div class="top-card">', unsafe_allow_html=True)
st.title("FinClusion: Alternative Credit Scoring")
st.caption("Credit-risk scoring for underbanked users from UPI, bill-payment and savings behaviour, built on a PySpark + HDFS pipeline")
st.markdown('</div>', unsafe_allow_html=True)

API_ONLINE = api_online()

if API_ONLINE:
    nav1, nav2, nav3 = st.columns(3)
    with nav1:
        st.page_link("pages/1_DAG_and_HDFS.py", label="Open Spark DAG Page")
    with nav2:
        st.link_button("Open HDFS Dashboard", "http://127.0.0.1:9870")
    with nav3:
        st.link_button("Open Spark Cluster UI", "http://localhost:8080")
    st.markdown("<div class=\"section-card\">", unsafe_allow_html=True)
    render_spark_panel()
    st.markdown("</div>", unsafe_allow_html=True)
else:
    st.info(
        "Hosted demo: scoring runs in-process on the model trained from the Spark ETL output. "
        "The HDFS + Spark cluster, the FastAPI service and live Spark job runs are part of the "
        "Docker Compose stack (see the README). A captured Spark DAG run is on the "
        "**DAG and HDFS** page in the sidebar."
    )

left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown("<div class=\"section-card\">", unsafe_allow_html=True)
    st.subheader("Single User Scoring")
    monthly_upi_transactions = st.number_input("Monthly UPI Transactions", min_value=0, value=12)
    avg_transaction_amount = st.number_input("Average Transaction Amount", min_value=0.0, value=900.0)
    bill_payment_timeliness = st.slider("Bill Payment Timeliness", 0.0, 1.0, 0.8)
    mobile_recharge_frequency = st.number_input("Mobile Recharge Frequency", min_value=0, value=7)
    age = st.number_input("Age", min_value=18, max_value=100, value=29)
    location_type = st.selectbox("Location Type", ["urban", "rural"])
    income = st.number_input("Income", min_value=0.0, value=35000.0)
    occupation = st.selectbox(
        "Occupation",
        ["farmer", "driver", "small_business", "teacher", "nurse", "gig_worker", "artisan", "student"],
    )
    savings_ratio = st.slider("Savings Ratio", 0.0, 1.0, 0.25)
    spending_ratio = st.slider("Spending Ratio", 0.0, 1.5, 0.65)
    payment_delay_days = st.number_input("Payment Delay Days", min_value=0, value=5)

    if st.button("Predict Risk"):
        payload = {
            "monthly_upi_transactions": int(monthly_upi_transactions),
            "avg_transaction_amount": float(avg_transaction_amount),
            "bill_payment_timeliness": float(bill_payment_timeliness),
            "mobile_recharge_frequency": int(mobile_recharge_frequency),
            "age": int(age),
            "location_type": location_type,
            "income": float(income),
            "occupation": occupation,
            "savings_ratio": float(savings_ratio),
            "spending_ratio": float(spending_ratio),
            "payment_delay_days": int(payment_delay_days),
        }

        try:
            result = score(payload)
            st.success("Prediction completed")
            st.metric("Risk Score", result["risk_score"])
            st.write(f"Risk Category: **{result['risk_category']}**")
            st.write(f"Repayment Probability: {result['probability_of_repayment']}")
        except Exception as ex:
            st.error(f"Scoring failed: {ex}")
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class=\"section-card\">", unsafe_allow_html=True)
    st.subheader("Batch Upload Scoring")
    uploaded_file = st.file_uploader("Upload CSV for scoring", type=["csv"])
    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview", batch_df.head())

        scored = []
        for _, row in batch_df.iterrows():
            payload = row.to_dict()
            try:
                scored.append({**payload, **score(payload)})
            except Exception:
                continue

        if scored:
            scored_df = pd.DataFrame(scored)
            st.dataframe(scored_df.head(20), use_container_width=True)
            st.download_button(
                "Download Scored CSV",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="scored_customers.csv",
                mime="text/csv",
            )
    st.markdown("</div>", unsafe_allow_html=True)

st.subheader("Portfolio Insights")

if TRAINING_DATA_PATH.exists():
    df = pd.read_csv(TRAINING_DATA_PATH)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        st.write("Model Summary", metrics)

    # Risk score = model's repayment probability x 100 (same as the scoring API).
    df["risk_score"] = (local_service().model.predict_proba(df)[:, 1] * 100).round(1)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.write("Risk Distribution")
        st.bar_chart(df["risk_score"].round(0).value_counts().sort_index())

    with c2:
        st.write("Income vs Risk")
        st.scatter_chart(df[["income", "risk_score"]], x="income", y="risk_score")

    with c3:
        st.write("Urban vs Rural Comparison")
        comp = df.groupby("location_type")["risk_score"].mean().reset_index()
        st.bar_chart(comp, x="location_type", y="risk_score")
else:
    st.info("Processed dataset not found. Run ETL and training first.")
