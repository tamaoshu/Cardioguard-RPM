"""Hysteresis + refractory alarm state machine (Session 8, offline A).

Offline-only. Reuses episode / AlertEvent types from eval_alarms.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from eval_alarms import (
    PRE_ALERT_FLOOR,
    SQI_MIN,
    AlertEvent,
    ReplayBundle,
    _episodes_for_record,
)
from preprocess_data import STEP_SEC, WINDOW_SEC
from sqi_analysis import expected_step_orig

SmoothMode = Literal["none", "median3", "median5"]

SMOOTH_WINDOW: dict[SmoothMode, int] = {
    "none": 1,
    "median3": 3,
    "median5": 5,
}


@dataclass(frozen=True)
class HysteresisConfig:
    theta_in: float
    theta_out: float
    k: int
    refractory: int
    smooth: SmoothMode
    sqi_mode: str  # none | pre_filter_ksqi

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if self.refractory < 0:
            raise ValueError(f"refractory must be >= 0, got {self.refractory}")
        if self.smooth not in SMOOTH_WINDOW:
            raise ValueError(f"unknown smooth mode: {self.smooth}")
        if self.theta_out > self.theta_in:
            raise ValueError("theta_out must be <= theta_in")
        if self.theta_out < PRE_ALERT_FLOOR - 1e-12:
            raise ValueError(f"theta_out must be >= {PRE_ALERT_FLOOR}")
        if self.sqi_mode not in {"none", "pre_filter_ksqi"}:
            raise ValueError(f"unknown sqi_mode: {self.sqi_mode}")


def causal_median(values: Sequence[float], window: int) -> list[float]:
    """Causal median over the last ``window`` values (prefix at the start)."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    out: list[float] = []
    buf: deque[float] = deque(maxlen=window)
    for v in values:
        buf.append(float(v))
        out.append(float(np.median(np.asarray(buf, dtype=np.float64))))
    return out


def _eligible(
    *,
    predicted_noise: bool,
    sqi: float,
    sqi_barrier: bool,
    sqi_min: float = SQI_MIN,
) -> bool:
    if predicted_noise:
        return False
    if sqi_barrier and float(sqi) < float(sqi_min):
        return False
    return True


def replay_record_hysteresis(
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
) -> ReplayBundle:
    """IDLE → ACTIVE (one alarm) → stay while p>=θ_out → refractory R → IDLE."""
    n = len(window_starts)
    if not (
        n
        == len(fs_values)
        == len(y_true)
        == len(p_arr)
        == len(predicted_noise)
        == len(sqi)
    ):
        raise ValueError("All stream arrays must have equal length")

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

    # State across contiguous hop segments; reset on gap.
    state: Literal["IDLE", "ACTIVE", "REFRACTORY"] = "IDLE"
    streak = 0
    refractory_left = 0
    series_p: list[float] = []
    series_smooth: list[float] = []
    prev_start: int | None = None
    prev_fs: int | None = None

    for pos in range(n):
        start = starts[pos]
        fs = fs_ord[pos]
        gap = False
        if prev_start is not None and prev_fs is not None:
            if fs != prev_fs or start != prev_start + expected_step_orig(fs):
                gap = True
        if gap:
            state = "IDLE"
            streak = 0
            refractory_left = 0
            series_p = []
            series_smooth = []

        series_p.append(p_raw[pos])
        # Recompute causal median only for the new suffix efficiently:
        # median of last min(win, len) values of series_p.
        buf = series_p[-win:]
        p_s = float(np.median(np.asarray(buf, dtype=np.float64)))
        series_smooth.append(p_s)

        eligible = _eligible(
            predicted_noise=noise_ord[pos],
            sqi=sqi_ord[pos],
            sqi_barrier=sqi_barrier,
        )

        if state == "REFRACTORY":
            # Exit window already counted; ignore next R windows.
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
            # Leave ACTIVE without emitting; enter refractory for R windows.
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
        first = None
        for alert in alerts:
            if ep.start_idx <= alert.trigger_pos <= ep.end_idx:
                first = alert
                break
        if first is not None:
            latencies.append(float(first.t_alert_sec - ep.t0_sec))

    return ReplayBundle(
        alerts=alerts,
        episodes=episodes,
        n_windows=n,
        detection_latency_sec=latencies,
    )


def summarize_hysteresis(
    bundles: Sequence[ReplayBundle],
    *,
    k: int,
    step_sec: float = STEP_SEC,
) -> dict[str, float | int]:
    """Same metrics as eval_alarms.summarize_replay plus n_false_alarm_events."""
    from eval_alarms import summarize_replay

    stats = dict(summarize_replay(bundles, k=k, step_sec=step_sec))
    # Each emitted alert is one event; false events == false alerts.
    stats["n_false_alarm_events"] = int(stats["n_false_alerts"])
    return stats


def theta_out_grid(theta_in: float) -> tuple[float, ...]:
    """θ_out ∈ {θ_in, θ_in−0.1, θ_in−0.2} clipped to ≥ 0.35, unique."""
    raw = (float(theta_in), float(theta_in) - 0.1, float(theta_in) - 0.2)
    clipped = [max(v, PRE_ALERT_FLOOR) for v in raw]
    # Preserve order, drop duplicates after clip.
    out: list[float] = []
    for v in clipped:
        vv = round(v, 10)
        if vv not in out:
            out.append(vv)
    return tuple(out)
