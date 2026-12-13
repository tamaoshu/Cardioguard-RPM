
from __future__ import annotations

from pathlib import Path

import pytest

from app.dsp_pipeline import ECGRingBuffer
from app.generator import SessionGenerator
from app.inference_engine import CardioInferenceEngine
from app.pipeline import TelemetryPipeline
from app.schemas import ControlMessage, GeneratorParams

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx"

@pytest.mark.asyncio
async def test_pipeline_publishes_packets_without_broker() -> None:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    import asyncio

    engine = CardioInferenceEngine(MODEL_PATH)
    buffer = ECGRingBuffer()
    generator = SessionGenerator(raw_dir=None)
    pipeline = TelemetryPipeline(
        telemetry_token=__import__("uuid").UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"),
        generator=generator,
        buffer=buffer,
        engine=engine,
        kafka=None,
        influx=None,
        chunk_size=10,
        chunk_interval_ms=1,
        engine_lock=asyncio.Lock(),
        feed_mode="internal",
    )

    await pipeline.apply_control(
        ControlMessage(
            telemetry_token=pipeline.telemetry_token,
            command="START_GENERATOR",
            mode="synthetic",
            params=GeneratorParams(bpm=75, rhythm_type="NORMAL", noise_level=0.02),
        )
    )

    for _ in range(160):
        await pipeline._tick()  # noqa: SLF001 — intentional smoke harness

    assert pipeline.packets_published == 160
    assert pipeline.last_analysis is not None
    analysis = pipeline.last_analysis["analysis"]
    assert buffer.is_ready()
    assert "probabilities" in analysis or analysis.get("window_ready") in {True, False}

    await pipeline.apply_control(
        ControlMessage(
            telemetry_token=pipeline.telemetry_token,
            command="UPDATE_GENERATOR",
            mode="synthetic",
            params=GeneratorParams(bpm=125, rhythm_type="AFIB", noise_level=0.08),
        )
    )
    status = generator.status()
    assert status["synthetic_params"]["rhythm_type"] == "afib"
    await pipeline.stop()

def test_onnx_latency_budget() -> None:
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    import numpy as np

    engine = CardioInferenceEngine(MODEL_PATH)
    window = np.zeros((1, 1, 1000), dtype=np.float32)
    for _ in range(10):
        engine.predict(window)
    latencies = [engine.predict(window).latency_ms for _ in range(50)]
    p50 = float(sorted(latencies)[len(latencies) // 2])
    assert p50 < 25.0, f"p50 latency {p50:.2f} ms exceeds 25 ms budget"


def test_deployed_model_is_final_config() -> None:
    """Deployed ONNX = split_v2 FINAL_CONFIG: no attention, thresholds 0.10/0.70."""
    if not MODEL_PATH.is_file():
        pytest.skip(f"ONNX model missing: {MODEL_PATH}")

    import numpy as np

    engine = CardioInferenceEngine(MODEL_PATH)
    info = engine.describe()
    assert info["split"] == "split_v2"
    assert info["attention"] is False
    assert engine.tau_arrhythmia == pytest.approx(0.10)
    assert engine.tau_noise == pytest.approx(0.70)

    window = np.random.default_rng(0).normal(0.0, 1.0, size=(1, 1, 1000)).astype(
        np.float32
    )
    result = engine.predict(window)
    assert result.attention_weights is None
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
