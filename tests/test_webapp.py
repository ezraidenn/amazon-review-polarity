import json
import logging

import pytest
from fastapi.testclient import TestClient

from amazon_reviews.webapp import create_app
from test_serving import FakeChar, fake_t5, service


@pytest.fixture(scope="module")
def client():
    app = create_app(service(t5_generate=fake_t5), info={"revisions": {}},
                     polarity_per_min=1000, generate_per_min=3)
    with TestClient(app) as c:
        yield c


def test_rest_polarity_and_request_id(client, caplog):
    with caplog.at_level(logging.INFO, logger="amazon_review_api"):
        r = client.post("/polarity", json={"text": "great blender"})
    body = r.json()
    assert r.status_code == 200 and body["polarity"] == 1 and 0.5 <= body["confidence"] <= 1
    assert r.headers["X-Request-ID"] == body["request_id"]
    logged = [json.loads(m) for m in caplog.messages if m.startswith("{")]
    assert any(e["request_id"] == body["request_id"] and e["status"] == 200 for e in logged)
    assert all("great blender" not in m for m in caplog.messages)  # review text never logged


def test_rest_validation_and_limits(client):
    assert client.post("/polarity", json={"text": ""}).status_code == 422
    assert client.post("/polarity", json={"text": "x" * 2001}).json()["error"] == "invalid_input"
    assert client.post("/polarity", content=b"[1,2]",
                       headers={"content-type": "application/json"}).status_code == 422
    big = client.post("/polarity", content=b'{"text": "' + b"x" * 9000 + b'"}',
                      headers={"content-type": "application/json"})
    assert big.status_code == 413


def test_rest_generate_rate_limit_and_unavailable(client):
    r = client.post("/generate", json={"text": "awful zipper"})
    assert r.status_code == 200 and r.json()["generated_text"] == "it is great"
    assert client.post("/generate", json={"text": "x", "model": "char"}).status_code == 503
    assert client.post("/generate", json={"text": "x"}).status_code == 200
    r = client.post("/generate", json={"text": "x"})
    assert r.status_code == 429 and r.json()["error"] == "rate_limited"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["models"]["generate"] == ["t5"]


def test_gradio_api_polarity(client):
    r = client.post("/gradio_api/call/polarity", json={"data": ["great blender"]})
    assert r.status_code == 200
    event_id = r.json()["event_id"]
    stream = client.get(f"/gradio_api/call/polarity/{event_id}").text
    data = [line[5:].strip() for line in stream.splitlines() if line.startswith("data:")]
    result = json.loads(data[-1])[0]
    assert result["polarity"] == 1 and "request_id" in result
