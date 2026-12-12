"""Unit tests for Session-4 offline alarm replay."""

from __future__ import annotations

import pandas as pd

from eval_alarms import (
    classify_risk_session4,
    replay_record,
    select_operating_point,
    structural_min_latency_sec,
    summarize_replay,
)


def test_structural_min_latency_k2() -> None:
    assert structural_min_latency_sec(2) == 12.0


def test_theta_below_floor_priority() -> None:
    # θ=0.20, p in [θ, floor) → NORMAL (not CRITICAL).
    assert (
        classify_risk_session4(
            0.25,
            predicted_noise=False,
            sqi=1.0,
            sqi_barrier=False,
            theta=0.20,
        )
        == "NORMAL"
    )
    assert (
        classify_risk_session4(
            0.40,
            predicted_noise=False,
            sqi=1.0,
            sqi_barrier=False,
            theta=0.20,
        )
        == "CRITICAL"
    )


def test_noise_veto_blocks_critical() -> None:
    assert (
        classify_risk_session4(
            0.95,
            predicted_noise=True,
            sqi=1.0,
            sqi_barrier=False,
            theta=0.70,
        )
        == "PRE_ALERT"
    )


def test_hop_gap_breaks_streak_and_latency_k2() -> None:
    # Two adjacent CRITICAL arrhythmia windows at fs=360 → one alert at K=2.
    # Starts 0 and 720 (= 2 s * 360). Alert time = 720/360 + 10 = 12 s.
    # Episode t0 = 0 → latency 12 s (= structural min).
    fs = 360
    step = 720
    bundle = replay_record(
        100,
        [0, step],
        [fs, fs],
        [1, 1],
        [0.9, 0.9],
        [False, False],
        [1.0, 1.0],
        k=2,
        theta=0.70,
        sqi_barrier=False,
    )
    assert len(bundle.alerts) == 1
    assert len(bundle.episodes) == 1
    assert bundle.detection_latency_sec == [12.0]

    # Non-adjacent third window alone cannot fire K=2 after reset.
    gapped = replay_record(
        100,
        [0, step, 10_000],
        [fs, fs, fs],
        [1, 1, 1],
        [0.9, 0.9, 0.9],
        [False, False, False],
        [1.0, 1.0, 1.0],
        k=2,
        theta=0.70,
        sqi_barrier=False,
    )
    assert len(gapped.alerts) == 1
    assert len(gapped.episodes) == 2  # gap splits arrhythmia series


def test_noise_windows_do_not_alert() -> None:
    fs = 360
    step = 720
    bundle = replay_record(
        100,
        [0, step],
        [fs, fs],
        [2, 2],
        [0.95, 0.95],
        [True, True],
        [1.0, 1.0],
        k=2,
        theta=0.70,
        sqi_barrier=False,
    )
    assert bundle.alerts == []


def test_selector_ignores_test_rows() -> None:
    rows = []
    # OOF/all: only θ=0.8,K=2,pre_filter meets sens>=0.90 with lowest FA.
    for theta, k, sqi, sens, fa in [
        (0.5, 1, "none", 0.95, 10.0),
        (0.8, 2, "pre_filter_ksqi", 0.92, 1.0),
        (0.8, 2, "none", 0.92, 1.0),
        (0.7, 3, "pre_filter_ksqi", 0.91, 1.0),
    ]:
        rows.append(
            {
                "split": "oof",
                "source": "all",
                "theta": theta,
                "k": k,
                "sqi_mode": sqi,
                "episode_sensitivity": sens,
                "false_alerts_per_hour": fa,
                "ppv": 0.5,
                "latency_median_sec": 12.0,
                "latency_p90_sec": 14.0,
            }
        )
    # Tempting test row must not be used.
    rows.append(
        {
            "split": "test",
            "source": "all",
            "theta": 0.5,
            "k": 1,
            "sqi_mode": "none",
            "episode_sensitivity": 0.99,
            "false_alerts_per_hour": 0.01,
            "ppv": 0.9,
            "latency_median_sec": 10.0,
            "latency_p90_sec": 11.0,
        }
    )
    chosen = select_operating_point(pd.DataFrame(rows))
    assert chosen["selected"] is True
    assert chosen["theta"] == 0.8
    assert chosen["k"] == 2
    assert chosen["sqi_mode"] == "pre_filter_ksqi"


def test_summarize_ppv_nan_when_no_alerts() -> None:
    empty = replay_record(
        1,
        [0],
        [360],
        [0],
        [0.1],
        [False],
        [1.0],
        k=2,
        theta=0.7,
        sqi_barrier=False,
    )
    stats = summarize_replay([empty], k=2)
    assert stats["n_alerts"] == 0
    assert stats["ppv"] != stats["ppv"]  # NaN
