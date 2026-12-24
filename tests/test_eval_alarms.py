from __future__ import annotations

import pandas as pd

from eval_alarms import (
    AlertEvent,
    classify_risk_session4,
    group_alert_events,
    replay_record,
    select_event_operating_point,
    select_operating_point,
    structural_min_latency_sec,
    summarize_event_replay,
    summarize_replay,
)


def test_structural_min_latency_k2() -> None:
    assert structural_min_latency_sec(2) == 12.0


def test_theta_below_floor_priority() -> None:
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
    assert len(gapped.episodes) == 2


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
    assert stats["ppv"] != stats["ppv"]


def test_group_alert_events_within_and_after_60s() -> None:
    alerts = [
        AlertEvent(100, 0, 10.0, False, segment_id=0),
        AlertEvent(100, 5, 70.0, False, segment_id=0),  # exactly 60s -> merges
        AlertEvent(100, 10, 130.1, False, segment_id=0),  # 60.1s -> new event
    ]
    events = group_alert_events(alerts, merge_gap_sec=60.0)
    assert len(events) == 2
    assert events[0].t_start_sec == 10.0
    assert events[0].t_last_sec == 70.0
    assert events[0].duration_sec == 60.0
    assert events[0].trigger_count == 2
    assert events[0].is_false is True
    assert events[1].trigger_count == 1
    assert events[1].t_start_sec == 130.1


def test_group_alert_events_splits_on_record_gap_even_within_60s() -> None:
    alerts = [
        AlertEvent(100, 0, 10.0, True, segment_id=0),
        AlertEvent(100, 1, 20.0, True, segment_id=1),
    ]
    events = group_alert_events(alerts, merge_gap_sec=60.0)
    assert len(events) == 2
    assert events[0].segment_id == 0
    assert events[1].segment_id == 1


def test_event_started_before_and_covered_episode_is_not_false() -> None:
    alerts = [
        AlertEvent(100, 0, 10.0, False, segment_id=0),
        AlertEvent(100, 2, 30.0, True, segment_id=0),
    ]
    events = group_alert_events(alerts, merge_gap_sec=60.0)
    assert len(events) == 1
    assert events[0].is_false is False
    assert events[0].started_before_and_covered_episode is True
    assert events[0].trigger_count == 2


def test_event_grouping_preserves_episode_sensitivity() -> None:
    fs = 360
    step = 720
    # 2 episodes separated by normal windows, with alerts inside both plus false alert before first.
    starts = [i * step for i in range(12)]
    y = [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
    p = [0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.1, 0.1]
    bundle = replay_record(
        100,
        starts,
        [fs] * 12,
        y,
        p,
        [False] * 12,
        [1.0] * 12,
        k=2,
        theta=0.70,
        sqi_barrier=False,
    )
    trig = summarize_replay([bundle], k=2)
    evt = summarize_event_replay([bundle], k=2, merge_gap_sec=60.0)
    assert evt["episode_sensitivity"] == trig["episode_sensitivity"]
    assert evt["n_episodes_detected"] == trig["n_episodes_detected"]
    assert evt["n_events"] < evt["n_alerts"]
    assert evt["n_events_started_before_episode"] == 1
    assert evt["n_false_events"] == 0


def test_select_event_operating_point_enforces_baseline_floor_and_ignores_test() -> None:
    df = pd.DataFrame(
        [
            {
                "split": "oof",
                "source": "all",
                "theta": 0.70,
                "k": 2,
                "sqi_mode": "none",
                "merge_gap_sec": 60.0,
                "episode_sensitivity": 0.614,
                "false_alerts_per_hour": 75.9,
                "false_events_per_hour": 5.7,
                "n_alerts": 5073,
                "n_events": 507,
                "events_per_episode": 0.5,
                "latency_median_sec": 12.0,
                "latency_p90_sec": 20.0,
                "false_events_total_duration_sec": 100.0,
                "n_events_started_before_episode": 10,
            },
            {
                "split": "oof",
                "source": "all",
                "theta": 0.80,
                "k": 3,
                "sqi_mode": "none",
                "merge_gap_sec": 60.0,
                "episode_sensitivity": 0.500,  # below baseline -> excluded
                "false_alerts_per_hour": 10.0,
                "false_events_per_hour": 1.0,
                "n_alerts": 1000,
                "n_events": 100,
                "events_per_episode": 0.4,
                "latency_median_sec": 14.0,
                "latency_p90_sec": 22.0,
                "false_events_total_duration_sec": 20.0,
                "n_events_started_before_episode": 1,
            },
            {
                "split": "oof",
                "source": "all",
                "theta": 0.50,
                "k": 3,
                "sqi_mode": "none",
                "merge_gap_sec": 60.0,
                "episode_sensitivity": 0.662,
                "false_alerts_per_hour": 60.9,
                "false_events_per_hour": 3.9,
                "n_alerts": 3853,
                "n_events": 480,
                "events_per_episode": 0.55,
                "latency_median_sec": 14.0,
                "latency_p90_sec": 24.0,
                "false_events_total_duration_sec": 80.0,
                "n_events_started_before_episode": 12,
            },
            {
                "split": "test",
                "source": "all",
                "theta": 0.80,
                "k": 1,
                "sqi_mode": "none",
                "merge_gap_sec": 60.0,
                "episode_sensitivity": 0.99,
                "false_alerts_per_hour": 0.1,
                "false_events_per_hour": 0.1,
                "n_alerts": 10,
                "n_events": 10,
                "events_per_episode": 0.99,
                "latency_median_sec": 10.0,
                "latency_p90_sec": 10.0,
                "false_events_total_duration_sec": 0.0,
                "n_events_started_before_episode": 0,
            },
        ]
    )
    chosen = select_event_operating_point(df)
    assert chosen["theta"] == 0.50
    assert chosen["k"] == 3
