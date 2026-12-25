import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.service import MODEL_PATH

# the model is not in git, so these tests are skipped where it is missing (such as CI)
pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model file not available")

CAR = dict(make="Toyota", model="Corolla", version="GLi 1.3 VVTi", make_year=2017, cc=1300,
           mileage=55000, assembly="Local", transmission="Manual", registered_city="Lahore")
client = TestClient(app)


def test_prediction_is_inside_range():
    out = client.post("/predict", json=CAR).json()
    assert 0 < out["low"] <= out["predicted_price"] <= out["high"]


def test_bad_year_is_rejected():
    assert client.post("/predict", json={**CAR, "make_year": 2050}).status_code == 422
