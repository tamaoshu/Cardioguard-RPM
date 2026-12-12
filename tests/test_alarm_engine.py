"""Unit tests for Session-8 hysteresis alarm state machine."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "results_new" / "alarm_v2"
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from alarm_engine import (  # noqa: E402
    HysteresisConfig,
    causal_median,
    replay_record_hysteresis,
    theta_out_grid,
)


FS = 360
STEP = 720  # 2 s * 360 Hz


def _cfg(**kwargs) -> HysteresisConfig:
    base = dict(
        theta_in=0.7,
        theta_out=0.5,
        k=2,
        refractory=0,
        smooth="none",
        sqi_mode="none",
    )
    base.update(kwargs)
    return HysteresisConfig(**base)


def _stream(
    n: int,
    *,
    p: float = 0.9,
    y: int = 1,
    noise: bool = False,
    sqi: float = 1.0,
    start0: int = 0,
):
    starts = [start0 + i * STEP for i in range(n)]
    return (
        starts,
        [FS] * n,
        [y] * n,
        [p] * n,
        [noise] * n,
        [sqi] * n,
    )


def test_causal_median_prefix() -> None:
    assert causal_median([0.1, 0.9, 0.2], 3) == [0.1, 0.5, 0.2]


def test_theta_out_grid_clips_floor() -> None:
    assert theta_out_grid(0.5) == (0.5, 0.4, 0.35)
    assert theta_out_grid(0.6) == (0.6, 0.5, 0.4)


def test_fires_on_k_windows() -> None:
    starts, fs, y, p, noise, sqi = _stream(3, p=0.9, y=1)
    bundle = replay_record_hysteresis(
        1, starts, fs, y, p, noise, sqi, config=_cfg(k=2, refractory=0)
    )
    assert len(bundle.alerts) == 1
    assert bundle.alerts[0].trigger_pos == 1


def test_active_does_not_duplicate_alarm() -> None:
    starts, fs, y, p, noise, sqi = _stream(6, p=0.9, y=1)
    bundle = replay_record_hysteresis(
        1,
        starts,
        fs,
        y,
        p,
        noise,
        sqi,
        config=_cfg(k=2, theta_in=0.7, theta_out=0.5, refractory=0),
    )
    # One entry into ACTIVE; stays ACTIVE while p high → no more alerts.
    assert len(bundle.alerts) == 1


def test_exit_on_theta_out_then_can_rearm() -> None:
    # Two CRITICAL, then drop below θ_out, then two CRITICAL again.
    p = [0.9, 0.9, 0.2, 0.9, 0.9]
    n = len(p)
    starts = [i * STEP for i in range(n)]
    bundle = replay_record_hysteresis(
        1,
        starts,
        [FS] * n,
        [1] * n,
        p,
        [False] * n,
        [1.0] * n,
        config=_cfg(k=2, theta_in=0.7, theta_out=0.5, refractory=0),
    )
    assert len(bundle.alerts) == 2
    assert [a.trigger_pos for a in bundle.alerts] == [1, 4]


def test_refractory_blocks_rearm() -> None:
    # Fire, exit, then immediately high again — refractory R=2 should block.
    p = [0.9, 0.9, 0.2, 0.9, 0.9, 0.9]
    n = len(p)
    starts = [i * STEP for i in range(n)]
    bundle = replay_record_hysteresis(
        1,
        starts,
        [FS] * n,
        [1] * n,
        p,
        [False] * n,
        [1.0] * n,
        config=_cfg(k=2, theta_in=0.7, theta_out=0.5, refractory=2),
    )
    # Alert at pos1; exit at pos2; refractory consumes pos3 and pos4;
    # pos5 alone cannot make K=2 → only one alert.
    assert len(bundle.alerts) == 1
    assert bundle.alerts[0].trigger_pos == 1


def test_hop_gap_resets_state() -> None:
    # Two high windows that are NOT adjacent → no K=2 fire.
    starts = [0, 10 * STEP]  # gap
    bundle = replay_record_hysteresis(
        1,
        starts,
        [FS, FS],
        [1, 1],
        [0.9, 0.9],
        [False, False],
        [1.0, 1.0],
        config=_cfg(k=2),
    )
    assert len(bundle.alerts) == 0

    # ACTIVE then gap: state resets; need K again after gap.
    starts2 = [0, STEP, STEP * 2, 100 * STEP, 100 * STEP + STEP]
    p2 = [0.9, 0.9, 0.9, 0.9, 0.9]
    n = len(starts2)
    bundle2 = replay_record_hysteresis(
        1,
        starts2,
        [FS] * n,
        [1] * n,
        p2,
        [False] * n,
        [1.0] * n,
        config=_cfg(k=2, refractory=0),
    )
    # Alert at second window of first segment; alert again after gap needs 2 windows.
    assert [a.trigger_pos for a in bundle2.alerts] == [1, 4]


def test_noise_veto_blocks_streak_and_hold() -> None:
    # High p but predicted Noise → never CRITICAL / never hold.
    starts, fs, y, p, _, sqi = _stream(4, p=0.95, y=0)
    noise = [True, True, True, True]
    bundle = replay_record_hysteresis(
        1, starts, fs, y, p, noise, sqi, config=_cfg(k=1, refractory=0)
    )
    assert len(bundle.alerts) == 0

    # Enter ACTIVE, then Noise window forces exit; with R=0 can re-enter later.
    p2 = [0.9, 0.9, 0.9, 0.9]
    noise2 = [False, False, True, False]
    starts2 = [i * STEP for i in range(4)]
    bundle2 = replay_record_hysteresis(
        1,
        starts2,
        [FS] * 4,
        [1] * 4,
        p2,
        noise2,
        [1.0] * 4,
        config=_cfg(k=2, theta_out=0.5, refractory=0),
    )
    # Alert at pos1; Noise at pos2 exits ACTIVE; pos3 alone with K=2 → still 1 alert.
    assert len(bundle2.alerts) == 1
