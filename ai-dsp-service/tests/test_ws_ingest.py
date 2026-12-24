from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

from app.inference_engine import CardioInferenceEngine
from app.pipeline import TelemetryPipeline
from app.dsp_pipeline import ECGRingBuffer
from app.generator import SessionGenerator, SyntheticParams, SyntheticSignalEngine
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
    samples = np.linspace(-1.0, 1.0, 10).tolist()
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
                "samples": [0.1 * float(x) for x in range(10)],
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


def test_ws_ingest_chunked_10_vs_single_array_identical_window_and_prediction() -> None:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    os.environ["KAFKA_ENABLED"] = "false"
    os.environ["INFLUX_ENABLED"] = "false"
    os.environ["AUTO_START_GENERATOR"] = "false"
    os.environ["LLM_ENABLED"] = "false"
    os.environ["TELEMETRY_WS_SECRET"] = "cardioguard-telemetry-ws-dev-secret"

    from fastapi.testclient import TestClient

    from app.main import app

    # Deterministic 14 s (1400 samples @ 100 Hz) ECG signal in millivolts (< 5.0 mV clip).
    async def _generate_mv() -> list[float]:
        engine = SyntheticSignalEngine(
            params=SyntheticParams(bpm=75, rhythm_type="normal", noise_level=0.05),
            seed=42,
        )
        chunks = [(await engine.next_batch(10)).samples for _ in range(140)]
        return [float(x) for x in np.concatenate(chunks).tolist()]

    samples_mv = asyncio.run(_generate_mv())
    assert len(samples_mv) == 1400
    assert max(abs(x) for x in samples_mv) < 5.0

    tok_chunked = UUID("11111111-2222-3333-4444-555555555501")
    tok_single = UUID("11111111-2222-3333-4444-555555555502")
    ts_base = 1732812345.0

    with TestClient(app) as client:
        with client.websocket_connect(_signed_ws_path(tok_chunked)) as ws_c:
            for i in range(0, 1400, 10):
                ws_c.send_text(
                    json.dumps(
                        {
                            "record_id": 100,
                            "timestamp": ts_base + (i + 10) / 100.0,
                            "sampling_rate": 100,
                            "samples": samples_mv[i : i + 10],
                            "ground_truth_label": "normal",
                        }
                    )
                )
            # Wait briefly for all 140 async frames to be processed before closing.
            import time

            for _ in range(50):
                p = app.state.sessions.get(tok_chunked)
                if p is not None and p.packets_published >= 140:
                    break
                time.sleep(0.05)

        with client.websocket_connect(_signed_ws_path(tok_single)) as ws_s:
            ws_s.send_text(
                json.dumps(
                    {
                        "record_id": 100,
                        "timestamp": ts_base + 14.0,
                        "sampling_rate": 100,
                        "samples": samples_mv,
                        "ground_truth_label": "normal",
                    }
                )
            )
            import time

            for _ in range(50):
                p = app.state.sessions.get(tok_single)
                if p is not None and p.packets_published >= 1:
                    break
                time.sleep(0.05)

        sessions: SessionManager = app.state.sessions
        p_chunked = sessions.get(tok_chunked)
        p_single = sessions.get(tok_single)
        assert p_chunked is not None and p_single is not None
        assert p_chunked.packets_published == 140
        assert p_single.packets_published == 1

        wr_chunked = asyncio.run(p_chunked.buffer.get_window_result())
        wr_single = asyncio.run(p_single.buffer.get_window_result())
        assert np.allclose(wr_chunked.filtered_window, wr_single.filtered_window, atol=1e-6)
        assert np.allclose(wr_chunked.tensor, wr_single.tensor, atol=1e-6)
        assert wr_chunked.sqi == pytest.approx(wr_single.sqi, abs=1e-6)
        assert wr_chunked.sqi > 0.45

        an_c = p_chunked.last_analysis["analysis"]
        an_s = p_single.last_analysis["analysis"]
        assert an_c["window_ready"] is True
        assert an_s["window_ready"] is True
        assert an_c["predicted_class"] == an_s["predicted_class"]
        for cls_key in ("NORMAL", "ARRHYTHMIA", "NOISE"):
            assert an_c["probabilities"][cls_key] == pytest.approx(
                an_s["probabilities"][cls_key], abs=1e-6
            )
