import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
DATA = Path(__file__).resolve().parent.parent / "data"
URL = "/predict/custom/classification"


@pytest.fixture
def valid():
    return json.loads((DATA / "request_valid.json").read_text())


def test_health():
    reply = client.get("/health")
    assert reply.status_code == 200
    assert "classification" in reply.json()["models"]


def test_valid_request(valid):
    reply = client.post(URL, json=valid)
    assert reply.status_code == 200
    body = reply.json()
    assert body["prediction"] == "van"
    assert sum(body["probabilities"].values()) == pytest.approx(1, abs=0.001)


def test_text_in_a_numeric_field():
    reply = client.post(URL, json=json.loads((DATA / "request_invalid.json").read_text()))
    assert reply.status_code == 422
    assert reply.json()["detail"][0]["loc"] == ["body", "features", "Elongatedness"]


def test_missing_and_unknown_fields(valid):
    del valid["features"]["Compactness"]
    valid["features"]["Colour"] = 1
    reply = client.post(URL, json=valid)
    assert reply.status_code == 422
    assert {e["loc"][-1] for e in reply.json()["detail"]} == {"Compactness", "Colour"}


def test_body_without_features():
    assert client.post(URL, json={"values": {}}).status_code == 422


def test_unknown_task(valid):
    assert client.post("/predict/custom/poetry", json=valid).status_code == 422


def test_task_without_a_model(valid, monkeypatch, tmp_path):
    monkeypatch.setattr("api.main.model_path", lambda task: tmp_path / "none.joblib")
    assert client.post(URL, json=valid).status_code == 404
