from fastapi.testclient import TestClient
from src.mp305.api import app

client = TestClient(app)


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict_valid():
    payload = {
        "loom_age_yr": 8.0,
        "thread_count": 1200.0,
        "power_cuts_min": 10.0,
        "weaver_exp_yr": 6.0,
        "humidity_pct": 60.0,
        "shift_hours": 8.0,
        "fabric": "cotton",
        "shed": "Shed 1",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    assert "prediction" in res.json()


def test_predict_validation_error():
    bad_payload = {
        "loom_age_yr": 70.0,
        "thread_count": 1200.0,
        "power_cuts_min": 10.0,
        "weaver_exp_yr": 6.0,
        "humidity_pct": 60.0,
        "shift_hours": 2.0,
        "fabric": "cotton",
        "shed": "Shed 1",
    }
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422
