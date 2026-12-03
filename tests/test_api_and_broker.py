from fastapi.testclient import TestClient
from src.api.main import app


def test_what_if_endpoint_and_state_sync():
    client = TestClient(app)

    res = client.post(
        "/simulate/what-if",
        json={"duration_minutes": 360, "arrival_rate_per_hour": 14.0, "seed": 7},
    )
    assert res.status_code == 200
    body = res.json()
    assert "summary" in body
    assert len(body["telemetry"]) > 10

    state_res = client.get("/state")
    assert state_res.status_code == 200
    assert "er_beds_occupied" in state_res.json()["state"]


def test_websocket_live_stream():
    client = TestClient(app)
    with client.websocket_connect("/ws/live-twin?speed_ms=10") as ws:
        first_msg = ws.receive_json()
        assert "time_min" in first_msg
        assert "icu_beds_occupied" in first_msg