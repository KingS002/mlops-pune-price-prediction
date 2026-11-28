
"""API tests for the UCI Real Estate Valuation model."""

from fastapi.testclient import TestClient

from src.app import app

client = TestClient(app)


def test_uci_health_endpoint():
    response = client.get("/uci/health")

    assert response.status_code == 200
    assert response.json()["status"] == (
        "UCI model is healthy and running."
    )


def test_uci_model_info_endpoint():
    response = client.get("/uci/model/info")

    assert response.status_code == 200

    data = response.json()

    assert data["model_type"] == "RandomForestRegressor"
    assert data["dataset"] == "UCI Real Estate Valuation"
    assert data["training_samples"] == 331
    assert data["testing_samples"] == 83
    assert len(data["features"]) == 10
    assert data["mae"] > 0
    assert data["rmse"] > 0
    assert -1 <= data["r2"] <= 1


def test_uci_prediction_endpoint():
    payload = {
        "transaction_date": 2013.25,
        "house_age": 10,
        "distance_to_mrt": 500,
        "convenience_stores": 5,
        "latitude": 24.98,
        "longitude": 121.54,
    }

    response = client.post("/uci/predict", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data["predicted_price"], float)
    assert data["predicted_price"] > 0
    assert data["unit"] == "historical price per unit area"
    assert data["features_used"] == 10


def test_uci_prediction_rejects_missing_fields():
    payload = {
        "transaction_date": 2013.25,
        "house_age": 10,
    }

    response = client.post("/uci/predict", json=payload)

    assert response.status_code == 422


def test_uci_prediction_rejects_negative_house_age():
    payload = {
        "transaction_date": 2013.25,
        "house_age": -5,
        "distance_to_mrt": 500,
        "convenience_stores": 5,
        "latitude": 24.98,
        "longitude": 121.54,
    }

    response = client.post("/uci/predict", json=payload)

    assert response.status_code == 422
