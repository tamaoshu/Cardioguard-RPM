from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from uuid import UUID

import pytest

from app.generator import _normalize_mitbih_amplitude
from app.inference_engine import CardioInferenceEngine
from app.pipeline import TelemetryPipeline
from app.dsp_pipeline import ECGRingBuffer
from app.generator import SessionGenerator
from app.schemas import RawIngestPacket
from app.session_manager import SessionManager

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx"
TOKEN = UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d")

def test_raw_ingest_packet_schema() -> None:
    packet = RawIngestPacket.model_validate(
        {
            "record_id": 100,
            "timestamp": 1732812345.12,
            "sampling_rate": 100,
            "samples": [0.1, 0.2, 0.3],
            "ground_truth_label": "normal",
        }
    )
    assert len(packet.samples) == 3
    assert packet.ground_truth_label == "normal"

@pytest.mark.asyncio
async def test_ingest_raw_chunk_increments_packets() -> None:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    engine = CardioInferenceEngine(MODEL_PATH)
    pipeline = TelemetryPipeline(
        telemetry_token=TOKEN,
        generator=SessionGenerator(raw_dir=None),
        buffer=ECGRingBuffer(),
        engine=engine,
        kafka=None,
        influx=None,
        chunk_size=10,
        chunk_interval_ms=1,
        engine_lock=asyncio.Lock(),
        feed_mode="external",
    )
    await pipeline.start(feed_mode="external")
    samples = _normalize_mitbih_amplitude(
        __import__("numpy").linspace(-1.0, 1.0, 10)
    ).tolist()
    await pipeline.ingest_raw_chunk(
        samples,
        ground_truth_label="normal",
        timestamp_ms=1_700_000_000_000,
    )
    assert pipeline.packets_published == 1
    assert pipeline.last_analysis is not None
    assert pipeline.last_analysis["signal_source"] == "edge"
    await pipeline.stop()

def _signed_ws_path(token: UUID) -> str:
    from app.telemetry_ws_auth import issue_query

    secret = os.environ.get("TELEMETRY_WS_SECRET", "cardioguard-telemetry-ws-dev-secret")
    return f"/ws/telemetry/{token}?{issue_query(token, secret)}"


@pytest.mark.asyncio
async def test_ws_ingest_via_fastapi() -> None:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    os.environ["KAFKA_ENABLED"] = "false"
    os.environ["INFLUX_ENABLED"] = "false"
    os.environ["AUTO_START_GENERATOR"] = "false"
    os.environ["LLM_ENABLED"] = "false"
    os.environ["TELEMETRY_WS_SECRET"] = "cardioguard-telemetry-ws-dev-secret"

    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        with client.websocket_connect(_signed_ws_path(TOKEN)) as ws:
            payload = {
                "record_id": 100,
                "timestamp": 1732812345.12,
                "sampling_rate": 100,
                "samples": [float(x) for x in range(10)],
                "ground_truth_label": "afib",
            }
            ws.send_text(json.dumps(payload))
            import time

            time.sleep(0.2)

        sessions: SessionManager = app.state.sessions
        pipeline = sessions.get(TOKEN)
        assert pipeline is not None
        assert pipeline.packets_published >= 1
        assert pipeline.feed_mode == "external"


def _assert_ws_unauthorized(client, path: str) -> None:
    with client.websocket_connect(path) as ws:
        msg = ws.receive()
        assert msg["type"] == "websocket.close"
        assert msg["code"] == 1008
        assert "unauthorized" in str(msg.get("reason", ""))


def test_ws_ingest_rejects_expired_and_foreign_sig() -> None:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    os.environ["KAFKA_ENABLED"] = "false"
    os.environ["INFLUX_ENABLED"] = "false"
    os.environ["AUTO_START_GENERATOR"] = "false"
    os.environ["LLM_ENABLED"] = "false"
    os.environ["TELEMETRY_WS_SECRET"] = "cardioguard-telemetry-ws-dev-secret"

    from fastapi.testclient import TestClient

    from app.main import app
    from app.telemetry_ws_auth import sign_telemetry_ws
    import time

    secret = os.environ["TELEMETRY_WS_SECRET"]
    other = UUID("11111111-1111-1111-1111-111111111111")
    exp = int(time.time()) + 600
    foreign_sig = sign_telemetry_ws(other, exp, secret)
    expired_exp = int(time.time()) - 30
    expired_sig = sign_telemetry_ws(TOKEN, expired_exp, secret)

    with TestClient(app) as client:
        _assert_ws_unauthorized(
            client, f"/ws/telemetry/{TOKEN}?exp={exp}&sig={foreign_sig}"
        )
        _assert_ws_unauthorized(
            client, f"/ws/telemetry/{TOKEN}?exp={expired_exp}&sig={expired_sig}"
        )
        _assert_ws_unauthorized(client, f"/ws/telemetry/{TOKEN}")
        assert app.state.sessions.get(TOKEN) is None
