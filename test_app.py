"""Tests for the FastAPI heart disease risk prediction app."""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

# A complete, valid set of patient features.
VALID_INPUT = {
    "age": 63.0,
    "sex": 1.0,
    "cp": 1.0,
    "trestbps": 145.0,
    "chol": 233.0,
    "fbs": 1.0,
    "restecg": 2.0,
    "thalach": 150.0,
    "exang": 0.0,
    "oldpeak": 2.3,
    "slope": 3.0,
    "ca": 0.0,
    "thal": 6.0,
}


def test_predict_valid_input():
    """A valid request returns 200 and a probability in [0, 1]."""
    response = client.post("/predict", json=VALID_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["risk_probability"] <= 1.0


def test_predict_binary_output():
    """The prediction field is always 0 or 1."""
    response = client.post("/predict", json=VALID_INPUT)
    data = response.json()
    assert data["prediction"] in (0, 1)


def test_predict_missing_field():
    """A request missing a required field returns 422."""
    incomplete = dict(VALID_INPUT)
    del incomplete["chol"]
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422
