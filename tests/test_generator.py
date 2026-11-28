

from __future__ import annotations

import asyncio
import math

import numpy as np

from synthetic_generator import (
    SyntheticParams,
    SyntheticSignalEngine,
    _gaussian_sum,
    resolve_ground_truth,
)

def test_sampling_frequency_batch_length() -> None:
    engine = SyntheticSignalEngine(sample_rate=100, seed=0)
    n = 50
    batch = engine.generate_batch(n)
    assert batch.samples.shape == (n,)
    assert batch.samples.dtype == np.float64
    assert abs(n / engine.sample_rate - 0.5) < 1e-12

def test_afib_rr_variance_exceeds_normal() -> None:
    normal = SyntheticSignalEngine(
        sample_rate=100,
        params=SyntheticParams(bpm=75.0, rhythm_type="normal", noise_level=0.0),
        seed=7,
    )
    afib = SyntheticSignalEngine(
        sample_rate=100,
        params=SyntheticParams(bpm=75.0, rhythm_type="afib", noise_level=0.0),
        seed=7,
    )
    rr_normal = normal.collect_rr_intervals(n_beats=100)
    rr_afib = afib.collect_rr_intervals(n_beats=100)
    assert rr_normal.size >= 20
    assert rr_afib.size >= 20
    assert float(np.std(rr_afib)) > 2.0 * float(np.std(rr_normal))

def test_gaussian_summation_numerical_stability() -> None:
    t = np.linspace(-2.0, 2.0, 1000)
    y = _gaussian_sum(t)
    assert y.shape == t.shape
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) < 10.0

    y2 = _gaussian_sum(
        t,
        components=((1.0, 0.0, 0.0), (0.5, 0.1, 1e-12), (-0.2, -0.05, 0.01)),
    )
    assert np.all(np.isfinite(y2))

def test_generate_batch_finite_under_extremes() -> None:
    engine = SyntheticSignalEngine(
        sample_rate=100,
        params=SyntheticParams(
            bpm=180.0,
            rhythm_type="tachycardia",
            noise_level=0.5,
            baseline_drift=True,
        ),
        seed=99,
    )
    batch = engine.generate_batch(1000)
    assert np.all(np.isfinite(batch.samples))
    assert batch.ground_truth_label in {"normal", "afib", "noise"}

def test_update_params_mid_stream() -> None:

    async def _run() -> None:
        engine = SyntheticSignalEngine(
            sample_rate=100,
            params=SyntheticParams(bpm=75.0, rhythm_type="normal"),
            seed=1,
        )
        first = await engine.next_batch(20)
        await engine.update_params(bpm=120.0, rhythm_type="afib", noise_level=0.1)
        second = await engine.next_batch(20)
        assert first.samples.shape == (20,)
        assert second.samples.shape == (20,)
        assert engine.params.rhythm_type == "afib"
        assert engine.params.bpm >= 101.0
        assert second.ground_truth_label == "afib"

    asyncio.run(_run())

def test_resolve_ground_truth_mapping() -> None:
    assert resolve_ground_truth("normal", 0.0) == "normal"
    assert resolve_ground_truth("bradycardia", 0.0) == "normal"
    assert resolve_ground_truth("tachycardia", 0.0) == "normal"
    assert resolve_ground_truth("afib", 0.0) == "afib"
    assert resolve_ground_truth("normal", 0.4) == "noise"
    assert resolve_ground_truth("afib", 0.4) == "noise"

def test_async_next_batch_via_asyncio_run() -> None:

    async def _run() -> None:
        engine = SyntheticSignalEngine(sample_rate=100, seed=3)
        batch = await engine.next_batch(10)
        assert batch.samples.size == 10
        assert math.isfinite(float(np.mean(batch.samples)))

    asyncio.run(_run())
