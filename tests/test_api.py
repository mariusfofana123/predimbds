from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
SETOSA = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_setosa():
    r = client.post("/predict", json=SETOSA)
    assert r.status_code == 200
    assert r.json()["classe"] == "setosa"


def test_predict_donnee_invalide():
    r = client.post("/predict", json={**SETOSA, "sepal_length": -1})
    assert r.status_code == 422
