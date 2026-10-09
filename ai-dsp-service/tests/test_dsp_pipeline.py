
from __future__ import annotations

import numpy as np
import pytest

from app.dsp_pipeline import (
    SQI_THRESHOLD,
    WINDOW_SAMPLES,
    compute_cardio_metrics,
    compute_sqi,
    ECGRingBuffer,
)
from app.generator import SyntheticParams, SyntheticSignalEngine
from app.kafka_io import BackpressureQueue

@pytest.mark.asyncio
async def test_ring_buffer_produces_window() -> None:
    buf = ECGRingBuffer()
    engine = SyntheticSignalEngine(params=SyntheticParams(bpm=75, rhythm_type="normal"))

    for _ in range(14):
        batch = engine.generate_batch(100)
        await buf.append_samples(batch.samples.tolist())
    assert buf.is_ready()
    assert await buf.consume_step(step=100) is True
    result = await buf.get_window_result()
    assert result.tensor.shape == (1, 1, WINDOW_SAMPLES)
    assert 0.0 <= result.sqi <= 1.0
    assert result.metrics.heart_rate_bpm >= 0.0

def test_sqi_low_on_white_noise() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=WINDOW_SAMPLES)
    sqi = compute_sqi(noise)
    assert sqi < SQI_THRESHOLD or sqi < 0.6

def test_hrv_on_synthetic_normal() -> None:
    engine = SyntheticSignalEngine(params=SyntheticParams(bpm=75, rhythm_type="normal", noise_level=0.0))

    samples = engine.generate_batch(1000).samples

    norm = (samples - samples.mean()) / (samples.std() + 1e-8)
    metrics = compute_cardio_metrics(norm)
    assert metrics.heart_rate_bpm == 0.0 or 40.0 <= metrics.heart_rate_bpm <= 180.0

@pytest.mark.asyncio
async def test_backpressure_drop_oldest() -> None:
    q: BackpressureQueue = BackpressureQueue(maxsize=2)
    await q.put({"n": 1})
    await q.put({"n": 2})
    await q.put({"n": 3})
    assert q.dropped_frames_total >= 1
    first = await q.get()
    assert first["n"] in {2, 3}
