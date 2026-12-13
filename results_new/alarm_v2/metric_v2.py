"""Session 8b: time-window detection metric (v2) and hysteresis state logging."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

from alarm_engine import (
    SMOOTH_WINDOW,
    HysteresisConfig,
    _eligible,
)
from eval_alarms import (
    AlertEvent,
    Episode,
    ReplayBundle,
    _episodes_for_record,
)
from preprocess_data import STEP_SEC, WINDOW_SEC
from sqi_analysis import expected_step_orig

LEAD_SEC = float(WINDOW_SEC)  # fixed 10 s; do not tune


def episode_end_sec(
    ep: Episode,
    starts: Sequence[int],
    fs_values: Sequence[int],
    *,
    window_sec: float = WINDOW_SEC,
) -> float:
    fs = max(int(fs_values[ep.end_idx]), 1)
    return float(starts[ep.end_idx]) / float(fs) + float(window_sec)


def detection_window(
    ep: Episode,
    starts: Sequence[int],
    fs_values: Sequence[int],
    *,
    lead_sec: float = LEAD_SEC,
    window_sec: float = WINDOW_SEC,
) -> tuple[float, float]:
    t0 = float(ep.t0_sec)
    t1 = episode_end_sec(ep, starts, fs_values, window_sec=window_sec)
    return t0 - float(lead_sec), t1


def summarize_replay_v2(
    bundles: Sequence[ReplayBundle],
    record_streams: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    k: int,
    step_sec: float = STEP_SEC,
    lead_sec: float = LEAD_SEC,
    window_sec: float = WINDOW_SEC,
) -> dict[str, float | int]:
    """Detection/FA with t_alert in [t_ep_start - lead, t_ep_end].

    ``record_streams`` aligns 1:1 with ``bundles``: (window_starts_sorted, fs_sorted).
    """
    if len(bundles) != len(record_streams):
        raise ValueError("bundles and record_streams length mismatch")

    n_windows = int(sum(b.n_windows for b in bundles))
    n_episodes = int(sum(len(b.episodes) for b in bundles))
    n_alerts = int(sum(len(b.alerts) for b in bundles))

    n_detected = 0
    n_true_alerts = 0
    n_false_alerts = 0
    latencies: list[float] = []
    n_true_alert_events = 0

    for bundle, (starts, fs_values) in zip(bundles, record_streams, strict=True):
        windows: list[tuple[float, float]] = [
            detection_window(
                ep, starts, fs_values, lead_sec=lead_sec, window_sec=window_sec
            )
            for ep in bundle.episodes
        ]
        alert_hits = [False] * len(bundle.alerts)
        for ep_i, (lo, hi) in enumerate(windows):
            first_lat = None
            for a_i, alert in enumerate(bundle.alerts):
                t = float(alert.t_alert_sec)
                if lo <= t <= hi:
                    alert_hits[a_i] = True
                    if first_lat is None:
                        first_lat = t - float(bundle.episodes[ep_i].t0_sec)
            if first_lat is not None:
                n_detected += 1
                latencies.append(float(first_lat))

        for hit in alert_hits:
            if hit:
                n_true_alerts += 1
                n_true_alert_events += 1
            else:
                n_false_alerts += 1

    hours = (n_windows * float(step_sec)) / 3600.0 if n_windows else float("nan")
    sens = float(n_detected / n_episodes) if n_episodes else float("nan")
    fa_per_hour = float(n_false_alerts / hours) if hours and hours > 0 else float("nan")
    ppv = float(n_true_alerts / n_alerts) if n_alerts else float("nan")
    alerts_per_ep = float(n_true_alerts / n_episodes) if n_episodes else float("nan")

    if latencies:
        med = float(np.median(latencies))
        p90 = float(np.percentile(latencies, 90))
    else:
        med = float("nan")
        p90 = float("nan")

    from eval_alarms import structural_min_latency_sec

    return {
        "n_windows": n_windows,
        "n_episodes": n_episodes,
        "n_episodes_detected": n_detected,
        "episode_sensitivity": sens,
        "n_alerts": n_alerts,
        "n_true_alerts": n_true_alerts,
        "n_false_alerts": n_false_alerts,
        "n_false_alarm_events": n_false_alerts,
        "false_alerts_per_hour": fa_per_hour,
        "ppv": ppv,
        "alerts_per_episode": alerts_per_ep,
        "latency_median_sec": med,
        "latency_p90_sec": p90,
        "structural_min_latency_sec": structural_min_latency_sec(k, step_sec=step_sec),
        "hours": float(hours) if n_windows else float("nan"),
        "metric_version": 2,
        "lead_sec": float(lead_sec),
    }


def replay_hysteresis_with_states(
    record_id: int,
    window_starts: Sequence[int],
    fs_values: Sequence[int],
    y_true: Sequence[int],
    p_arr: Sequence[float],
    predicted_noise: Sequence[bool],
    sqi: Sequence[float],
    *,
    config: HysteresisConfig,
    window_sec: float = WINDOW_SEC,
) -> tuple[ReplayBundle, list[str], list[int], list[int]]:
    """Same automaton as replay_record_hysteresis, plus per-window state log.

    Returns (bundle, states_sorted, starts_sorted, fs_sorted).
    """
    n = len(window_starts)
    order = np.argsort(np.asarray(window_starts, dtype=np.int64), kind="mergesort")
    starts = [int(window_starts[i]) for i in order]
    fs_ord = [int(fs_values[i]) for i in order]
    y_ord = [int(y_true[i]) for i in order]
    p_raw = [float(p_arr[i]) for i in order]
    noise_ord = [bool(predicted_noise[i]) for i in order]
    sqi_ord = [float(sqi[i]) for i in order]

    episodes = _episodes_for_record(record_id, y_ord, starts, fs_ord)
    episode_membership = np.full(n, -1, dtype=np.int64)
    for ep_i, ep in enumerate(episodes):
        episode_membership[ep.start_idx : ep.end_idx + 1] = ep_i

    win = SMOOTH_WINDOW[config.smooth]
    sqi_barrier = config.sqi_mode == "pre_filter_ksqi"
    alerts: list[AlertEvent] = []
    states: list[str] = []

    state: Literal["IDLE", "ACTIVE", "REFRACTORY"] = "IDLE"
    streak = 0
    refractory_left = 0
    series_p: list[float] = []
    prev_start: int | None = None
    prev_fs: int | None = None

    for pos in range(n):
        start = starts[pos]
        fs = fs_ord[pos]
        if prev_start is not None and prev_fs is not None:
            if fs != prev_fs or start != prev_start + expected_step_orig(fs):
                state = "IDLE"
                streak = 0
                refractory_left = 0
                series_p = []

        # State at the beginning of this window (after hop-gap reset).
        states.append(state)

        series_p.append(p_raw[pos])
        p_s = float(np.median(np.asarray(series_p[-win:], dtype=np.float64)))
        eligible = _eligible(
            predicted_noise=noise_ord[pos],
            sqi=sqi_ord[pos],
            sqi_barrier=sqi_barrier,
        )

        if state == "REFRACTORY":
            refractory_left -= 1
            if refractory_left <= 0:
                state = "IDLE"
                streak = 0
            prev_start = start
            prev_fs = fs
            continue

        if state == "ACTIVE":
            hold = eligible and p_s >= float(config.theta_out)
            if hold:
                prev_start = start
                prev_fs = fs
                continue
            if config.refractory > 0:
                state = "REFRACTORY"
                refractory_left = int(config.refractory)
            else:
                state = "IDLE"
                streak = 0
            prev_start = start
            prev_fs = fs
            continue

        # IDLE
        if eligible and p_s >= float(config.theta_in):
            streak += 1
            if streak >= int(config.k):
                t_alert = float(start) / float(max(fs, 1)) + float(window_sec)
                in_ep = int(episode_membership[pos]) >= 0
                alerts.append(AlertEvent(record_id, pos, t_alert, in_ep))
                state = "ACTIVE"
                streak = 0
        else:
            streak = 0
        prev_start = start
        prev_fs = fs

    latencies: list[float] = []
    for ep in episodes:
        first = next(
            (a for a in alerts if ep.start_idx <= a.trigger_pos <= ep.end_idx),
            None,
        )
        if first is not None:
            latencies.append(float(first.t_alert_sec - ep.t0_sec))

    bundle = ReplayBundle(
        alerts=alerts,
        episodes=episodes,
        n_windows=n,
        detection_latency_sec=latencies,
    )
    return bundle, states, starts, fs_ord
