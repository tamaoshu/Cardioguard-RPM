
from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.inference_engine import CardioInferenceEngine
from app.schemas import ControlMessage, GeneratorParams
from app.session_manager import SessionCapacityError, SessionManager

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx"

TOKEN_A = UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d")
TOKEN_B = UUID("a1a1a1a1-b2b2-c3c3-d4d4-e5e5e5e5e5e5")

def _manager(max_sessions: int = 16) -> SessionManager:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")
    engine = CardioInferenceEngine(MODEL_PATH)
    return SessionManager(
        engine=engine,
        engine_lock=asyncio.Lock(),
        kafka=None,
        influx=None,
        dataset_records=None,
        chunk_size=10,
        chunk_interval_ms=1,
        max_sessions=max_sessions,
    )

@pytest.mark.asyncio
async def test_lazy_create_two_tokens_have_independent_generators() -> None:
    manager = _manager()
    try:
        a = await manager.ensure_session(TOKEN_A, feed_mode="internal")
        b = await manager.ensure_session(TOKEN_B, feed_mode="internal")
        assert a is not b
        assert a.generator is not b.generator
        assert a.buffer is not b.buffer
        assert manager.session_count == 2

        await a.apply_control(
            ControlMessage(
                telemetry_token=TOKEN_A,
                command="START_GENERATOR",
                mode="synthetic",
                params=GeneratorParams(bpm=70, rhythm_type="NORMAL"),
            )
        )
        await b.apply_control(
            ControlMessage(
                telemetry_token=TOKEN_B,
                command="START_GENERATOR",
                mode="synthetic",
                params=GeneratorParams(bpm=110, rhythm_type="AFIB"),
            )
        )
        assert a.generator.status()["synthetic_params"]["bpm"] == 70.0
        assert b.generator.status()["synthetic_params"]["rhythm_type"] == "afib"
    finally:
        await manager.stop_all()

@pytest.mark.asyncio
async def test_dispatch_control_creates_session_for_new_uuid() -> None:
    manager = _manager()
    fresh = uuid4()
    try:
        await manager.dispatch_control(
            {
                "telemetry_token": str(fresh),
                "command": "START_GENERATOR",
                "mode": "synthetic",
                "params": {"bpm": 75, "rhythm_type": "NORMAL", "noise_level": 0.02},
            }
        )
        pipeline = manager.get(fresh)
        assert pipeline is not None
        assert pipeline.feed_mode == "internal"
        assert pipeline.generator.running is True
    finally:
        await manager.stop_all()

@pytest.mark.asyncio
async def test_max_sessions_raises() -> None:
    manager = _manager(max_sessions=1)
    try:
        await manager.ensure_session(TOKEN_A, feed_mode="internal")
        with pytest.raises(SessionCapacityError):
            await manager.ensure_session(TOKEN_B, feed_mode="internal")
    finally:
        await manager.stop_all()

@pytest.mark.asyncio
async def test_external_then_start_switches_to_internal() -> None:
    manager = _manager()
    try:
        pipeline = await manager.ensure_session(TOKEN_A, feed_mode="external")
        assert pipeline.feed_mode == "external"
        assert pipeline.generator.running is False

        await manager.dispatch_control(
            {
                "telemetry_token": str(TOKEN_A),
                "command": "START_GENERATOR",
                "mode": "synthetic",
                "params": {},
            }
        )
        assert pipeline.feed_mode == "internal"
        assert pipeline.generator.running is True
    finally:
        await manager.stop_all()
