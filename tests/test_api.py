from fastapi.testclient import TestClient
import pytest

from api.main import app


BASE_PAYLOAD = {
    "loan_amnt": 15000.0,
    "int_rate": 11.49,
    "installment": 494.57,
    "annual_inc": 75000.0,
    "dti": 16.5,
    "fico_range_low": 700.0,
    "fico_range_high": 704.0,
    "open_acc": 9.0,
    "pub_rec": 0.0,
    "revol_bal": 12400.0,
    "revol_util": 42.3,
    "total_acc": 21.0,
    "mort_acc": 1.0,
    "pub_rec_bankruptcies": 0.0,
    "term": "36 months",
    "grade": "B",
    "sub_grade": "B3",
    "emp_length": "5 years",
    "home_ownership": "MORTGAGE",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
    "addr_state": "CA",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert 0.0 < data["optimal_threshold"] < 1.0


def test_predict_valid_payload_contract(client):
    resp = client.post("/predict", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()

    assert 0.0 <= body["pd_score"] <= 1.0
    assert body["decision"] in {"APPROVE", "REJECT"}
    assert isinstance(body["uncertainty_flag"], bool)
    assert body["recommended_action"] in {"APPROVE", "REJECT", "MANUAL_REVIEW"}
    assert len(body["top_3_shap_reasons"]) == 3
    assert body["latency_ms"] > 0


def test_predict_low_risk_applicant_approved(client):
    low_risk = {
        **BASE_PAYLOAD,
        "loan_amnt": 6000.0,
        "int_rate": 6.49,
        "installment": 183.86,
        "annual_inc": 165000.0,
        "dti": 4.2,
        "fico_range_low": 790.0,
        "fico_range_high": 794.0,
        "revol_util": 8.0,
        "grade": "A",
        "sub_grade": "A1",
    }
    resp = client.post("/predict", json=low_risk)
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "APPROVE"
    assert body["pd_score"] <= body["threshold_used"]


def test_predict_high_risk_applicant_rejected(client):
    high_risk = {
        **BASE_PAYLOAD,
        "loan_amnt": 35000.0,
        "int_rate": 26.99,
        "installment": 1068.0,
        "annual_inc": 32000.0,
        "dti": 38.5,
        "fico_range_low": 620.0,
        "fico_range_high": 624.0,
        "revol_util": 94.0,
        "grade": "F",
        "sub_grade": "F4",
        "term": "60 months",
    }
    resp = client.post("/predict", json=high_risk)
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "REJECT"
    assert body["pd_score"] > body["threshold_used"]


def test_predict_optional_null_fields_handled(client):
    sparse_payload = {
        **BASE_PAYLOAD,
        "open_acc": None,
        "pub_rec": None,
        "revol_bal": None,
        "revol_util": None,
        "total_acc": None,
        "mort_acc": None,
        "pub_rec_bankruptcies": None,
        "emp_length": None,
    }
    resp = client.post("/predict", json=sparse_payload)
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["pd_score"] <= 1.0


def test_predict_invalid_payload_returns_422(client):
    bad_payload = {**BASE_PAYLOAD, "loan_amnt": -5000.0, "addr_state": "CALIFORNIA"}
    resp = client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_predict_latency_within_budget(client):
    _ = client.post("/predict", json=BASE_PAYLOAD)  # warm call
    resp = client.post("/predict", json=BASE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.json()["latency_ms"] < 100.0