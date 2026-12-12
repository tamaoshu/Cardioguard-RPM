from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4
from unittest.mock import AsyncMock

import pytest

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx"
TOKEN = UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d")


@pytest.fixture()
def api_client(monkeypatch: pytest.MonkeyPatch):
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    monkeypatch.setenv("KAFKA_ENABLED", "false")
    monkeypatch.setenv("INFLUX_ENABLED", "false")
    monkeypatch.setenv("AUTO_START_GENERATOR", "false")
    monkeypatch.setenv("LLM_ENABLED", "false")

    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as client:
        yield client, app


def test_health_and_status(api_client) -> None:
    client, _app = api_client
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["service"] == "ai-dsp-service"
    assert body["kafka_enabled"] is False
    assert body["influx_enabled"] is False

    status = client.get("/status")
    assert status.status_code == 200
    assert "active_count" in status.json()
    assert "sessions" in status.json()


def test_control_start_and_stop(api_client) -> None:
    client, app = api_client
    token = uuid4()

    start = client.post(
        f"/control/{token}",
        json={
            "command": "START_GENERATOR",
            "mode": "synthetic",
            "params": {"bpm": 72, "rhythm_type": "NORMAL", "noise_level": 0.01},
        },
    )
    assert start.status_code == 200
    payload = start.json()
    assert payload["accepted"] is True
    assert payload["generator"]["running"] is True

    stop = client.post(
        f"/control/{token}",
        json={"command": "STOP_GENERATOR", "mode": "synthetic", "params": {}},
    )
    assert stop.status_code == 200
    assert stop.json()["generator"]["running"] is False

    missing = client.post(
        f"/control/{uuid4()}",
        json={"command": "STOP_GENERATOR", "mode": "synthetic", "params": {}},
    )
    assert missing.status_code == 200
    assert missing.json()["note"] == "no active session"


def test_control_capacity_returns_503(api_client) -> None:
    client, app = api_client
    app.state.sessions.max_sessions = 1
    first = uuid4()
    second = uuid4()

    ok = client.post(
        f"/control/{first}",
        json={"command": "START_GENERATOR", "mode": "synthetic", "params": {}},
    )
    assert ok.status_code == 200

    blocked = client.post(
        f"/control/{second}",
        json={"command": "START_GENERATOR", "mode": "synthetic", "params": {}},
    )
    assert blocked.status_code == 503


def test_llm_soap_strips_pii(api_client) -> None:
    client, app = api_client
    app.state.llm = AsyncMock()
    app.state.llm.generate_soap = AsyncMock(
        return_value={"soap_summary_text": "S: ok\nO: n/a\nA: n/a\nP: n/a", "source": "fallback"}
    )

    resp = client.post(
        "/llm/soap",
        json={
            "session_metrics": {
                "hr_bpm_mean": 70,
                "full_name": "Secret",
                "email": "x@y.z",
                "patient_name": "P",
                "medical_history": "hx",
                "pii": "nope",
            }
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["source"] == "fallback"
    assert "S:" in body["soap_summary_text"]

    called_metrics = app.state.llm.generate_soap.await_args.args[0]
    assert "full_name" not in called_metrics
    assert "email" not in called_metrics
    assert called_metrics["hr_bpm_mean"] == 70


def test_ws_rejects_invalid_payload(api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEMETRY_WS_SECRET", "cardioguard-telemetry-ws-dev-secret")
    from app.telemetry_ws_auth import issue_query

    client, _app = api_client
    q = issue_query(TOKEN, "cardioguard-telemetry-ws-dev-secret")
    with client.websocket_connect(f"/ws/telemetry/{TOKEN}?{q}") as ws:
        ws.send_text("not-json")
        try:
            ws.receive()
        except Exception:
            pass
    assert _app.state.sessions.get(TOKEN) is not None
