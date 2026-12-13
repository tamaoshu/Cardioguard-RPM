from __future__ import annotations

import numpy as np

from dsp_filter import bandpass_filter
from sqi_analysis import (
    SQI_THRESHOLD,
    band_power_ratio,
    classify_risk,
    compute_sqi_with_clip,
    peak_normalize,
    replay_false_noise_alerts,
)


def test_post_filter_white_noise_sqi_near_one() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 1.0, size=1000)
    filtered = bandpass_filter(noise, fs=100, f_low=0.5, f_high=8.0)
    scaled = peak_normalize(filtered)
    sqi = compute_sqi_with_clip(scaled)
    assert sqi > 0.9


def test_raw_white_noise_band_ratio_low() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 1.0, size=1000)
    ratio = band_power_ratio(noise, f_low=0.5, f_high=8.0)
    assert ratio < 0.35


def test_risk_unreliable_resets_and_gap_breaks_streak() -> None:
    # Three consecutive CRITICAL Noise windows → one false alert at K=2, then reset.
    starts = [0, 720, 1440]
    fs = [360, 360, 360]
    y = [2, 2, 2]
    p_arr = [0.9, 0.9, 0.9]
    sqi = [0.9, 0.9, 0.9]
    result = replay_false_noise_alerts(
        starts, fs, y, p_arr, sqi, k=2, sqi_barrier=False
    )
    assert result.false_noise_alerts == 1
    assert result.total_alerts == 1

    # Low SQI on second window resets streak → no alert.
    sqi_blocked = [0.9, 0.1, 0.9]
    blocked = replay_false_noise_alerts(
        starts, fs, y, p_arr, sqi_blocked, k=2, sqi_barrier=True
    )
    assert blocked.false_noise_alerts == 0
    assert classify_risk(0.9, 0.1, sqi_barrier=True) == "UNRELIABLE"

    # Non-adjacent hop breaks streak.
    gapped = replay_false_noise_alerts(
        [0, 720, 3000],
        fs,
        y,
        p_arr,
        sqi,
        k=2,
        sqi_barrier=False,
    )
    assert gapped.false_noise_alerts == 1  # first two still fire; third alone does not
    alone = replay_false_noise_alerts(
        [0, 3000],
        [360, 360],
        [2, 2],
        [0.9, 0.9],
        [0.9, 0.9],
        k=2,
        sqi_barrier=False,
    )
    assert alone.false_noise_alerts == 0


def test_sqi_threshold_constant_matches_deployed() -> None:
    assert SQI_THRESHOLD == 0.45
