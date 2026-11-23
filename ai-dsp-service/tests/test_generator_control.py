
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.generator import (
    MITBIH_TARGET_PEAK,
    SessionGenerator,
    _normalize_mitbih_amplitude,
    try_load_dataset_records,
)

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

def test_normalize_mitbih_amplitude_peak() -> None:
    adc = np.array([900.0, 1000.0, 1100.0, 950.0], dtype=np.float64)
    out = _normalize_mitbih_amplitude(adc)
    assert float(np.max(np.abs(out))) == pytest.approx(MITBIH_TARGET_PEAK)
    assert abs(float(np.mean(out))) < 1e-9

@pytest.mark.asyncio
async def test_dataset_batch_fits_oscilloscope_scale() -> None:
    if not (RAW_DIR / "100.csv").is_file():
        pytest.skip(f"MIT-BIH CSVs missing under {RAW_DIR}")

    records = try_load_dataset_records(RAW_DIR)
    assert records is not None
    for name, sig in records.items():
        assert float(np.max(np.abs(sig))) <= MITBIH_TARGET_PEAK + 1e-6, name

    gen = SessionGenerator(raw_dir=RAW_DIR)
    status = await gen.apply_control(command="START_GENERATOR", mode="dataset", profile="normal")
    assert status["requested_mode"] == "dataset"
    assert status["mode"] == "dataset"
    assert status["running"] is True

    batch = await gen.next_batch(100)
    peak = float(np.max(np.abs(batch.samples)))
    assert peak < 5.0
    assert peak <= MITBIH_TARGET_PEAK * 1.5

@pytest.mark.asyncio
async def test_start_generator_applies_dataset_mode() -> None:
    if not (RAW_DIR / "100.csv").is_file():
        pytest.skip(f"MIT-BIH CSVs missing under {RAW_DIR}")

    gen = SessionGenerator(raw_dir=RAW_DIR)
    assert gen.mode == "synthetic"
    await gen.apply_control(command="START_GENERATOR", mode="dataset", profile="arrhythmia")
    assert gen.mode == "dataset"
    assert gen.status()["current_profile"] == "arrhythmia"

@pytest.mark.asyncio
async def test_dataset_update_does_not_require_synthetic_defaults() -> None:
    if not (RAW_DIR / "100.csv").is_file():
        pytest.skip(f"MIT-BIH CSVs missing under {RAW_DIR}")

    gen = SessionGenerator(raw_dir=RAW_DIR)
    await gen.apply_control(command="START_GENERATOR", mode="dataset", profile="normal")

    await gen.apply_control(command="UPDATE_GENERATOR", mode="dataset", profile="noise")
    assert gen.status()["current_profile"] == "noise"
    assert float(gen.status()["noise_injection_level"]) == 0.0

@pytest.mark.asyncio
async def test_optional_generator_params_empty() -> None:
    from app.schemas import ControlMessage, GeneratorParams

    msg = ControlMessage.model_validate(
        {
            "telemetry_token": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
            "command": "UPDATE_GENERATOR",
            "mode": "dataset",
            "params": {"profile": "normal"},
        }
    )
    assert msg.params.profile == "normal"
    assert msg.params.bpm is None
    assert msg.params.noise_level is None
    assert msg.params.rhythm_type is None
    assert GeneratorParams().bpm is None
