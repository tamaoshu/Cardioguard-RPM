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

@pytest.mark.asyncio
async def test_filter_chunk_preview_tracks_live_raw() -> None:
    buf = ECGRingBuffer()
    engine = SyntheticSignalEngine(
        params=SyntheticParams(bpm=75, rhythm_type="normal", noise_level=0.02)
    )
    previews: list[np.ndarray] = []
    for _ in range(50):
        batch = engine.generate_batch(10)
        raw = batch.samples.tolist()
        await buf.append_samples(raw)
        preview = await buf.filter_chunk_preview(raw)
        assert len(preview) == len(raw)
        assert all(np.isfinite(preview))
        previews.append(np.asarray(preview, dtype=np.float64))

    assert not np.allclose(previews[-1], previews[-2])
    joined = np.concatenate(previews[-10:])
    assert float(np.std(joined)) > 1e-3


@pytest.mark.asyncio
async def test_display_preview_band_differs_from_inference_band() -> None:
    """Перегляд осцилографа використовує ширшу смугу, ніж вхідне вікно моделі"""
    from app.dsp_pipeline import F_HIGH, F_HIGH_DISPLAY, bandpass_filter, design_bandpass_sos

    assert F_HIGH_DISPLAY > F_HIGH
    rng = np.random.default_rng(0)
    t = np.arange(400, dtype=np.float64) / 100.0
    signal = np.sin(2 * np.pi * 1.5 * t) + 0.4 * np.sin(2 * np.pi * 20.0 * t)
    signal += 0.05 * rng.normal(size=t.shape)

    sos_model = design_bandpass_sos(fs=100, f_high=F_HIGH)
    sos_display = design_bandpass_sos(fs=100, f_high=F_HIGH_DISPLAY)
    model = bandpass_filter(signal, fs=100, sos=sos_model)
    display = bandpass_filter(signal, fs=100, sos=sos_display)
    assert float(np.std(display)) > float(np.std(model))


@pytest.mark.asyncio
async def test_filter_preview_matches_trailing_window_length() -> None:
    """Потікові відфільтровані фрагменти залишаються синхронізованими з оригіналом; готове вікно має довжину 1000"""
    buf = ECGRingBuffer()
    engine = SyntheticSignalEngine(
        params=SyntheticParams(bpm=75, rhythm_type="normal", noise_level=0.05)
    )
    raw_joined: list[float] = []
    filt_joined: list[float] = []
    for _ in range(150):
        batch = engine.generate_batch(10)
        raw = batch.samples.tolist()
        await buf.append_samples(raw)
        preview = await buf.filter_chunk_preview(raw)
        assert len(preview) == len(raw)
        raw_joined.extend(raw)
        filt_joined.extend(preview)

    assert len(raw_joined) == len(filt_joined)
    assert buf.is_ready()
    window = await buf.get_window_result()
    assert window.filtered_window.shape[0] == WINDOW_SAMPLES
    tail = np.asarray(filt_joined[-WINDOW_SAMPLES:], dtype=np.float64)
    assert np.isfinite(tail).all()
    assert float(np.std(tail)) > 1e-4

def test_sqi_low_on_white_noise() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=WINDOW_SAMPLES)
    sqi = compute_sqi(noise)
    assert sqi < SQI_THRESHOLD or sqi < 0.6


def test_post_filter_sqi_near_one_after_bandpass() -> None:
    from app.dsp_pipeline import bandpass_filter, resolve_sqi

    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=WINDOW_SAMPLES)
    filtered = bandpass_filter(noise)
    sqi = resolve_sqi(raw_window=noise, filtered_window=filtered, mode="post_filter")
    assert sqi > 0.9


def test_pre_filter_ksqi_maps_below_threshold_to_unreliable_score() -> None:
    from app.dsp_pipeline import map_ksqi_to_quality_score, resolve_sqi

    rng = np.random.default_rng(2)
    noise = rng.normal(0.0, 1.0, size=WINDOW_SAMPLES)
    score = resolve_sqi(
        raw_window=noise,
        filtered_window=noise,
        mode="pre_filter_ksqi",
        ksqi_threshold=1.99,
    )
    assert score == 0.0
    assert map_ksqi_to_quality_score(5.0, threshold=1.99) == 1.0

def test_hrv_on_synthetic_normal() -> None:
    engine = SyntheticSignalEngine(params=SyntheticParams(bpm=75, rhythm_type="normal", noise_level=0.0))
    samples = engine.generate_batch(1000).samples
    norm = (samples - samples.mean()) / (samples.std() + 1e-8)
    metrics = compute_cardio_metrics(norm)
    assert metrics.heart_rate_bpm == 0.0 or 40.0 <= metrics.heart_rate_bpm <= 180.0

@pytest.mark.asyncio
async def test_filter_chunk_preview_has_no_chunk_boundary_downward_spikes() -> None:
    from scipy.signal import find_peaks, sosfilt, sosfilt_zi

    buf = ECGRingBuffer()
    engine = SyntheticSignalEngine(
        params=SyntheticParams(bpm=75, rhythm_type="normal", noise_level=0.0)
    )
    chunks: list[np.ndarray] = []
    previews: list[float] = []
    for _ in range(300):
        raw = engine.generate_batch(10).samples
        chunks.append(raw)
        await buf.append_samples(raw.tolist())
        previews.extend(await buf.filter_chunk_preview(raw.tolist()))

    raw_all = np.concatenate(chunks)
    streamed = np.asarray(previews, dtype=np.float64)
    zi0 = sosfilt_zi(buf._sos_display) * float(raw_all[0])  # noqa: SLF001
    continuous, _ = sosfilt(buf._sos_display, raw_all, zi=zi0)  # noqa: SLF001

    assert np.allclose(streamed, continuous, atol=1e-12)
    assert float(np.min(streamed)) > -0.45

    peaks, _ = find_peaks(raw_all, distance=33, height=0.9)
    assert peaks.size >= 30
    for p in peaks:
        lo = max(0, int(p) - 1)
        hi = min(streamed.size, int(p) + 2)
        assert float(np.max(streamed[lo:hi])) > 0.8


@pytest.mark.asyncio
async def test_backpressure_drop_oldest() -> None:
    q: BackpressureQueue = BackpressureQueue(maxsize=2)
    await q.put({"n": 1})
    await q.put({"n": 2})
    await q.put({"n": 3})
    assert q.dropped_frames_total >= 1
    first = await q.get()
    assert first["n"] in {2, 3}


@pytest.mark.asyncio
async def test_wideband_model_f_high_keeps_sqi_and_hrv_on_8hz_reference() -> None:
    """Широка смуга 0.5–40 Гц подається лише на tensor моделі; SQI та ЧСС/HRV лишаються на 0.5–8 Гц."""
    t = np.arange(1400, dtype=np.float64) / 100.0
    sig = np.sin(2.0 * np.pi * 1.2 * t) + 0.6 * np.sin(2.0 * np.pi * 22.0 * t)

    buf_8 = ECGRingBuffer(model_f_high=8.0)
    buf_40 = ECGRingBuffer(model_f_high=40.0)
    await buf_8.append_samples(sig.tolist())
    await buf_40.append_samples(sig.tolist())

    res_8 = await buf_8.get_window_result()
    res_40 = await buf_40.get_window_result()

    assert res_8.sqi == pytest.approx(res_40.sqi)
    assert res_8.metrics == res_40.metrics
    assert np.array_equal(res_8.filtered_window, res_40.filtered_window)
    assert not np.allclose(res_8.tensor, res_40.tensor)

    freqs = np.fft.rfftfreq(WINDOW_SAMPLES, d=1.0 / 100.0)
    win = np.hanning(WINDOW_SAMPLES)
    p8 = np.abs(np.fft.rfft(res_8.tensor[0, 0] * win)) ** 2
    p40 = np.abs(np.fft.rfft(res_40.tensor[0, 0] * win)) ** 2
    hf8 = float(np.sum(p8[freqs > 15.0]) / np.sum(p8))
    hf40 = float(np.sum(p40[freqs > 15.0]) / np.sum(p40))
    assert hf8 < 1e-4
    assert hf40 > 0.1
