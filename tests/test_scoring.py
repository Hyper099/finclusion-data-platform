import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from models.predict import CreditScoringService, add_derived_features
from utils.config import TRAINING_DATA_PATH
from utils.risk import probability_to_risk_score, risk_category_from_score

PAYLOAD = {
    "monthly_upi_transactions": 12,
    "avg_transaction_amount": 900.0,
    "bill_payment_timeliness": 0.8,
    "mobile_recharge_frequency": 7,
    "age": 29,
    "location_type": "urban",
    "income": 35000.0,
    "occupation": "teacher",
    "savings_ratio": 0.25,
    "spending_ratio": 0.65,
    "payment_delay_days": 5,
}


@pytest.mark.parametrize(
    ("score", "band"),
    [(0, "High Risk"), (39.99, "High Risk"), (40, "Medium Risk"), (69.99, "Medium Risk"), (70, "Low Risk")],
)
def test_risk_bands(score, band):
    assert risk_category_from_score(score) == band


def test_probability_is_clipped():
    assert probability_to_risk_score(1.7) == 100
    assert probability_to_risk_score(-0.2) == 0


def test_derived_features_match_spark_etl():
    # The Spark ETL output must agree with the online feature logic row by row.
    df = pd.read_csv(TRAINING_DATA_PATH).head(200)
    for row in df.to_dict("records"):
        derived = add_derived_features(row)
        assert derived["digital_activity_score"] == pytest.approx(row["digital_activity_score"], rel=1e-6)
        assert derived["financial_discipline_score"] == pytest.approx(row["financial_discipline_score"], rel=1e-6)
        assert derived["is_underbanked"] == row["is_underbanked"]


def test_service_and_api_agree():
    in_process = CreditScoringService().predict(PAYLOAD)
    with TestClient(app) as client:
        response = client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json() == in_process
    assert in_process["risk_category"] in {"High Risk", "Medium Risk", "Low Risk"}


def test_api_rejects_invalid_input():
    with TestClient(app) as client:
        response = client.post("/predict", json={**PAYLOAD, "location_type": "moon"})
    assert response.status_code == 422
