import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mlops_lab.gate import decide

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def home(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    return AppTest.from_file(str(ROOT / "Home.py"), default_timeout=60).run()


def test_home_page_predicts(home):
    home.button[0].click().run()
    assert not home.exception
    assert home.metric[0].value == "Van"
    assert "Accept automatically" in home.success[0].value


def test_odd_outline_goes_to_an_operator(home):
    odd = [o for o in home.selectbox[0].options if o.startswith("Odd")][0]
    home.selectbox[0].select(odd).run()
    home.button[0].click().run()
    assert not home.exception
    assert "Send to an operator" in home.warning[0].value


@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_own_data_pages_open(task):
    script = f"from views import custom\ncustom.render('{task}')"
    page = AppTest.from_string(script, default_timeout=60).run()
    assert not page.exception
    assert "Upload a file" in page.info[0].value


def test_api_and_app_agree(monkeypatch):
    """The web app gives the same answer through the API as from the file."""
    from fastapi.testclient import TestClient

    from api.main import app
    from mlops_lab import client

    values = json.loads((ROOT / "data" / "request_valid.json").read_text())["features"]
    monkeypatch.delenv("API_URL", raising=False)
    direct = client.get_prediction("classification", values)
    api = TestClient(app)
    monkeypatch.setenv("API_URL", "http://testserver")
    monkeypatch.setattr(
        client.requests, "post", lambda url, json, timeout: api.post(url, json=json)
    )
    assert client.get_prediction("classification", values) == direct


def test_low_confidence_goes_to_an_operator():
    chances = {"bus": 0.05, "van": 0.40, "opel": 0.30, "saab": 0.25}
    d = decide({"probabilities": chances, "unfamiliar": False, "outside_range": []})
    assert d["group"] == "Car" and d["confidence"] == pytest.approx(0.55)
    assert len(d["reasons"]) == 1
