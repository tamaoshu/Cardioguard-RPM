from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sensor_emulator import adc_to_mv, load_raw_telemetry

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def test_adc_to_mv_converts_mitbih_scale() -> None:
    adc = np.array([824.0, 1024.0, 1224.0], dtype=np.float64)
    got = adc_to_mv(adc)
    assert np.allclose(got, np.array([-1.0, 0.0, 1.0]), atol=1e-12)


def test_load_raw_telemetry_returns_millivolts_below_sqi_clip() -> None:
    csv_path = RAW_DIR / "105.csv"
    if not csv_path.is_file():
        pytest.skip(f"MIT-BIH CSV missing: {csv_path}")

    sig_mv = load_raw_telemetry(RAW_DIR, 105)
    assert sig_mv.ndim == 1
    assert sig_mv.size > 1000
    assert float(np.max(np.abs(sig_mv))) < 5.0
    assert abs(float(np.mean(sig_mv))) < 1.0
