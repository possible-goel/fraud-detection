"""Tests for the FastAPI scoring service.

The MLflow registry is replaced with a stub estimator so the endpoints can be
exercised without a tracking server or a trained model.
"""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from tests.conftest import make_transactions


class StubModel:
    """Scores a transaction purely on its Amount, so results are predictable."""

    def predict_proba(self, X):
        high = (X["Amount"] > 500).astype(float)
        return np.column_stack([1 - high, high])


@pytest.fixture
def transaction_payload():
    row = make_transactions(n=1, seed=1).drop(columns=["Class"]).iloc[0]
    return {k: float(v) for k, v in row.items()}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A client whose app has a stub model and a temporary prediction log."""
    monkeypatch.setattr(api_main, "PRED_LOG_PATH", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(api_main, "API_SECRET_KEY", "")
    monkeypatch.setattr(
        api_main,
        "_load_model",
        lambda: api_main.LoadedModel(model=StubModel(), version="test", uri="models:/stub/test"),
    )
    with TestClient(api_main.app) as c:
        yield c


@pytest.fixture
def unloaded_client(tmp_path, monkeypatch):
    """A client whose model failed to load, to check the degraded responses."""
    monkeypatch.setattr(api_main, "PRED_LOG_PATH", tmp_path / "predictions.jsonl")
    monkeypatch.setattr(api_main, "API_SECRET_KEY", "")
    monkeypatch.setattr(api_main, "_load_model", api_main.LoadedModel)
    with TestClient(api_main.app) as c:
        yield c


class TestHealth:
    def test_reports_ok_when_the_model_is_loaded(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True

    def test_reports_degraded_without_a_model(self, unloaded_client):
        body = unloaded_client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False

    def test_model_endpoint_describes_the_loaded_model(self, client):
        body = client.get("/model").json()
        assert body["version"] == "test"
        assert body["uri"] == "models:/stub/test"

    def test_model_endpoint_is_unavailable_without_a_model(self, unloaded_client):
        assert unloaded_client.get("/model").status_code == 503


class TestPredict:
    def test_scores_a_single_transaction(self, client, transaction_payload):
        response = client.post("/predict", json={"transactions": [transaction_payload]})
        assert response.status_code == 200
        body = response.json()
        assert len(body["results"]) == 1
        assert body["model_version"] == "test"
        assert 0.0 <= body["results"][0]["fraud_probability"] <= 1.0

    def test_results_keep_the_submitted_order(self, client, transaction_payload):
        batch = [
            {**transaction_payload, "Amount": 10.0},
            {**transaction_payload, "Amount": 900.0},
            {**transaction_payload, "Amount": 20.0},
        ]
        results = client.post("/predict", json={"transactions": batch}).json()["results"]
        assert [r["transaction_index"] for r in results] == [0, 1, 2]
        assert [r["is_fraud"] for r in results] == [False, True, False]

    def test_threshold_override_is_applied(self, client, transaction_payload):
        payload = {"transactions": [{**transaction_payload, "Amount": 900.0}], "threshold": 1.0}
        result = client.post("/predict", json=payload).json()["results"][0]
        assert result["threshold_used"] == 1.0
        assert result["is_fraud"] is True  # the stub returns exactly 1.0

    def test_each_request_gets_its_own_id(self, client, transaction_payload):
        body = {"transactions": [transaction_payload]}
        first = client.post("/predict", json=body).json()["request_id"]
        second = client.post("/predict", json=body).json()["request_id"]
        assert first != second

    def test_requests_are_appended_to_the_log(self, client, transaction_payload, tmp_path):
        client.post("/predict", json={"transactions": [transaction_payload] * 2})
        lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["n_transactions"] == 2
        assert entry["model_version"] == "test"
        assert len(entry["scores"]) == 2

    def test_returns_503_without_a_model(self, unloaded_client, transaction_payload):
        response = unloaded_client.post("/predict", json={"transactions": [transaction_payload]})
        assert response.status_code == 503


class TestValidation:
    def test_empty_batch_is_rejected(self, client):
        assert client.post("/predict", json={"transactions": []}).status_code == 422

    def test_negative_amount_is_rejected(self, client, transaction_payload):
        payload = {"transactions": [{**transaction_payload, "Amount": -1.0}]}
        assert client.post("/predict", json=payload).status_code == 422

    def test_missing_feature_is_rejected(self, client, transaction_payload):
        payload = {"transactions": [{k: v for k, v in transaction_payload.items() if k != "V14"}]}
        assert client.post("/predict", json=payload).status_code == 422

    def test_out_of_range_threshold_is_rejected(self, client, transaction_payload):
        payload = {"transactions": [transaction_payload], "threshold": 1.5}
        assert client.post("/predict", json=payload).status_code == 422


class TestApiKey:
    @pytest.fixture
    def secured_client(self, client, monkeypatch):
        monkeypatch.setattr(api_main, "API_SECRET_KEY", "s3cret")
        return client

    def test_request_without_a_key_is_rejected(self, secured_client, transaction_payload):
        response = secured_client.post("/predict", json={"transactions": [transaction_payload]})
        assert response.status_code == 401

    def test_wrong_key_is_rejected(self, secured_client, transaction_payload):
        response = secured_client.post(
            "/predict",
            json={"transactions": [transaction_payload]},
            headers={"X-API-Key": "wrong"},
        )
        assert response.status_code == 401

    def test_correct_key_is_accepted(self, secured_client, transaction_payload):
        response = secured_client.post(
            "/predict",
            json={"transactions": [transaction_payload]},
            headers={"X-API-Key": "s3cret"},
        )
        assert response.status_code == 200

    def test_health_stays_open(self, secured_client):
        assert secured_client.get("/health").status_code == 200
