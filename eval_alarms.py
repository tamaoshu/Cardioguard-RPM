from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_split import decode_record
from preprocess_data import STEP_SEC, WINDOW_SEC
from sqi_analysis import expected_step_orig
from train import predict_with_thresholds

logger = logging.getLogger(__name__)

RiskStatus = Literal["UNRELIABLE", "NORMAL", "PRE_ALERT", "CRITICAL"]

LABEL_ARR: int = 1
LABEL_NOISE: int = 2
PRE_ALERT_FLOOR: float = 0.35
SQI_MIN: float = 0.45
TAU_ARR_FINAL: float = 0.10
TAU_NOISE_FINAL: float = 0.70

THETA_GRID: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8)
K_GRID: tuple[int, ...] = (1, 2, 3)
SQI_MODES: tuple[str, ...] = ("none", "pre_filter_ksqi")
REPORT_SOURCES: tuple[str, ...] = ("all", "AFDB", "MIT-BIH")
DEFAULT_MERGE_GAP_SEC: float = 60.0
BOOTSTRAP_SAMPLES_DEFAULT: int = 1000
BOOTSTRAP_SEED_DEFAULT: int = 20261212
BASELINE_THETA: float = 0.70
BASELINE_K: int = 2
BASELINE_SQI_MODE: str = "none"

DEFAULT_OUT = Path("results_new/alarms")
DEFAULT_SELECTION_RULE = Path("docs/evaluation/alarm_selection_rule.md")
DEFAULT_KSQI_ALIGNMENT = Path("results_new/sqi/alignment.json")


def structural_min_latency_sec(k: int, *, window_sec: float = WINDOW_SEC, step_sec: float = STEP_SEC) -> float:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return float(window_sec + (k - 1) * step_sec)


def record_source(record_id: int) -> str:
    return decode_record(int(record_id)).source


def mapped_ksqi_score(ksqi: float, *, threshold: float) -> float:
    if not np.isfinite(ksqi):
        return 0.0
    return 1.0 if float(ksqi) >= float(threshold) else 0.0


def classify_risk_session4(
    p_arrhythmia: float,
    *,
    predicted_noise: bool,
    sqi: float,
    sqi_barrier: bool,
    theta: float,
    pre_alert_floor: float = PRE_ALERT_FLOOR,
    sqi_min: float = SQI_MIN,
) -> RiskStatus:
    if sqi_barrier and float(sqi) < float(sqi_min):
        return "UNRELIABLE"
    if predicted_noise:
        return "NORMAL" if float(p_arrhythmia) < float(pre_alert_floor) else "PRE_ALERT"
    if float(p_arrhythmia) < float(pre_alert_floor):
        return "NORMAL"
    if float(p_arrhythmia) < float(theta):
        return "PRE_ALERT"
    return "CRITICAL"


def predicted_noise_mask(
    p_normal: np.ndarray,
    p_arr: np.ndarray,
    p_noise: np.ndarray,
    *,
    tau_arr: float = TAU_ARR_FINAL,
    tau_noise: float = TAU_NOISE_FINAL,
) -> np.ndarray:
    probs = np.column_stack(
        [
            np.asarray(p_normal, dtype=np.float64),
            np.asarray(p_arr, dtype=np.float64),
            np.asarray(p_noise, dtype=np.float64),
        ]
    )
    preds = predict_with_thresholds(probs, tau=tau_arr, noise_threshold=tau_noise)
    return preds == LABEL_NOISE


@dataclass(frozen=True)
class Episode:
    record_id: int
    start_idx: int
    end_idx: int
    t0_sec: float


@dataclass(frozen=True)
class AlertEvent:
    record_id: int
    trigger_pos: int
    t_alert_sec: float
    in_episode: bool
    segment_id: int = 0


@dataclass(frozen=True)
class GroupedAlertEvent:
    record_id: int
    segment_id: int
    triggers: tuple[AlertEvent, ...]
    start_pos: int
    end_pos: int
    t_start_sec: float
    t_last_sec: float
    duration_sec: float
    trigger_count: int
    is_false: bool
    started_before_and_covered_episode: bool


@dataclass(frozen=True)
class ReplayBundle:
    alerts: list[AlertEvent]
    episodes: list[Episode]
    n_windows: int
    detection_latency_sec: list[float]


def _episodes_for_record(
    record_id: int,
    y_true: Sequence[int],
    window_starts: Sequence[int],
    fs_values: Sequence[int],
) -> list[Episode]:
    episodes: list[Episode] = []
    n = len(y_true)
    i = 0
    while i < n:
        if int(y_true[i]) != LABEL_ARR:
            i += 1
            continue
        j = i
        while j + 1 < n and int(y_true[j + 1]) == LABEL_ARR:
            next_ok = int(window_starts[j + 1]) == int(window_starts[j]) + expected_step_orig(
                int(fs_values[j])
            ) and int(fs_values[j + 1]) == int(fs_values[j])
            if not next_ok:
                break
            j += 1
        fs0 = max(int(fs_values[i]), 1)
        t0 = float(window_starts[i]) / float(fs0)
        episodes.append(Episode(record_id, i, j, t0))
        i = j + 1
    return episodes


def replay_record(
    record_id: int,
    window_starts: Sequence[int],
    fs_values: Sequence[int],
    y_true: Sequence[int],
    p_arr: Sequence[float],
    predicted_noise: Sequence[bool],
    sqi: Sequence[float],
    *,
    k: int,
    theta: float,
    sqi_barrier: bool,
    pre_alert_floor: float = PRE_ALERT_FLOOR,
    sqi_min: float = SQI_MIN,
    window_sec: float = WINDOW_SEC,
) -> ReplayBundle:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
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
    p_ord = [float(p_arr[i]) for i in order]
    noise_ord = [bool(predicted_noise[i]) for i in order]
    sqi_ord = [float(sqi[i]) for i in order]

    episodes = _episodes_for_record(record_id, y_ord, starts, fs_ord)
    episode_membership = np.full(n, -1, dtype=np.int64)
    for ep_i, ep in enumerate(episodes):
        episode_membership[ep.start_idx : ep.end_idx + 1] = ep_i

    alerts: list[AlertEvent] = []
    streak = 0
    segment_id = 0
    prev_start: int | None = None
    prev_fs: int | None = None

    for pos in range(n):
        start = starts[pos]
        fs = fs_ord[pos]
        if prev_start is not None and prev_fs is not None:
            if fs != prev_fs or start != prev_start + expected_step_orig(fs):
                streak = 0
                segment_id += 1
        risk = classify_risk_session4(
            p_ord[pos],
            predicted_noise=noise_ord[pos],
            sqi=sqi_ord[pos],
            sqi_barrier=sqi_barrier,
            theta=theta,
            pre_alert_floor=pre_alert_floor,
            sqi_min=sqi_min,
        )
        if risk == "CRITICAL":
            streak += 1
            if streak >= k:
                t_alert = float(start) / float(max(fs, 1)) + float(window_sec)
                in_ep = int(episode_membership[pos]) >= 0
                alerts.append(
                    AlertEvent(record_id, pos, t_alert, in_ep, segment_id=segment_id)
                )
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


def summarize_replay(
    bundles: Sequence[ReplayBundle],
    *,
    k: int,
    step_sec: float = STEP_SEC,
) -> dict[str, float | int]:
    n_windows = int(sum(b.n_windows for b in bundles))
    episodes = [ep for b in bundles for ep in b.episodes]
    alerts = [a for b in bundles for a in b.alerts]
    latencies = [lat for b in bundles for lat in b.detection_latency_sec]

    n_episodes = len(episodes)
    n_alerts = len(alerts)
    n_true_alerts = sum(1 for a in alerts if a.in_episode)
    n_false_alerts = n_alerts - n_true_alerts

    detected = 0
    for b in bundles:
        for ep in b.episodes:
            if any(ep.start_idx <= a.trigger_pos <= ep.end_idx for a in b.alerts):
                detected += 1

    hours = (n_windows * float(step_sec)) / 3600.0 if n_windows else float("nan")
    sens = float(detected / n_episodes) if n_episodes else float("nan")
    fa_per_hour = float(n_false_alerts / hours) if hours and hours > 0 else float("nan")
    ppv = float(n_true_alerts / n_alerts) if n_alerts else float("nan")
    alerts_per_ep = float(n_true_alerts / n_episodes) if n_episodes else float("nan")

    if latencies:
        med = float(np.median(latencies))
        p90 = float(np.percentile(latencies, 90))
    else:
        med = float("nan")
        p90 = float("nan")

    return {
        "n_windows": n_windows,
        "n_episodes": n_episodes,
        "n_episodes_detected": detected,
        "episode_sensitivity": sens,
        "n_alerts": n_alerts,
        "n_true_alerts": n_true_alerts,
        "n_false_alerts": n_false_alerts,
        "false_alerts_per_hour": fa_per_hour,
        "ppv": ppv,
        "alerts_per_episode": alerts_per_ep,
        "latency_median_sec": med,
        "latency_p90_sec": p90,
        "structural_min_latency_sec": structural_min_latency_sec(k, step_sec=step_sec),
        "hours": float(hours) if n_windows else float("nan"),
    }


def group_alert_events(
    alerts: Sequence[AlertEvent],
    *,
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
) -> list[GroupedAlertEvent]:
    if merge_gap_sec < 0.0:
        raise ValueError(f"merge_gap_sec must be >= 0, got {merge_gap_sec}")
    if not alerts:
        return []

    groups: list[list[AlertEvent]] = []
    for alert in alerts:
        if not groups:
            groups.append([alert])
            continue
        prev = groups[-1][-1]
        same_stream = (
            alert.record_id == prev.record_id and alert.segment_id == prev.segment_id
        )
        dt = float(alert.t_alert_sec - prev.t_alert_sec)
        if same_stream and 0.0 <= dt <= float(merge_gap_sec) + 1e-9:
            groups[-1].append(alert)
        else:
            groups.append([alert])

    events: list[GroupedAlertEvent] = []
    for triggers in groups:
        first = triggers[0]
        last = triggers[-1]
        any_in_ep = any(a.in_episode for a in triggers)
        events.append(
            GroupedAlertEvent(
                record_id=first.record_id,
                segment_id=first.segment_id,
                triggers=tuple(triggers),
                start_pos=first.trigger_pos,
                end_pos=last.trigger_pos,
                t_start_sec=float(first.t_alert_sec),
                t_last_sec=float(last.t_alert_sec),
                duration_sec=float(last.t_alert_sec - first.t_alert_sec),
                trigger_count=len(triggers),
                is_false=not any_in_ep,
                started_before_and_covered_episode=(not first.in_episode) and any_in_ep,
            )
        )
    return events


def summarize_event_replay(
    bundles: Sequence[ReplayBundle],
    *,
    k: int,
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
    step_sec: float = STEP_SEC,
) -> dict[str, float | int]:
    base = summarize_replay(bundles, k=k, step_sec=step_sec)
    events = [
        ev
        for b in bundles
        for ev in group_alert_events(b.alerts, merge_gap_sec=merge_gap_sec)
    ]
    n_events = len(events)
    n_false_events = sum(1 for ev in events if ev.is_false)
    n_true_events = n_events - n_false_events
    n_started_before = sum(1 for ev in events if ev.started_before_and_covered_episode)
    false_duration = float(sum(ev.duration_sec for ev in events if ev.is_false))
    hours = float(base["hours"])
    n_episodes = int(base["n_episodes"])
    false_events_per_hour = (
        float(n_false_events / hours) if np.isfinite(hours) and hours > 0 else float("nan")
    )
    events_per_ep = float(n_true_events / n_episodes) if n_episodes else float("nan")

    return {
        **base,
        "merge_gap_sec": float(merge_gap_sec),
        "n_events": n_events,
        "n_true_events": n_true_events,
        "n_false_events": n_false_events,
        "false_events_per_hour": false_events_per_hour,
        "events_per_episode": events_per_ep,
        "false_events_total_duration_sec": false_duration,
        "n_events_started_before_episode": n_started_before,
    }


def load_ksqi_threshold(alignment_path: Path) -> float:
    data = json.loads(alignment_path.read_text(encoding="utf-8"))
    return float(data["ksqi_youden_threshold_oof"])


def verify_alignment(windows: pd.DataFrame, preds: pd.DataFrame, *, label: str) -> None:
    if len(windows) != len(preds):
        raise ValueError(f"{label}: windows {len(windows)} != preds {len(preds)}")
    if not np.array_equal(
        windows["y_true"].to_numpy(), preds["y_true"].to_numpy()
    ):
        raise ValueError(f"{label}: y_true mismatch vs predictions parquet")
    if not np.array_equal(
        windows["record_id"].to_numpy(), preds["record_id"].to_numpy()
    ):
        raise ValueError(f"{label}: record_id mismatch vs predictions parquet")


def prepare_frame(
    windows: pd.DataFrame,
    *,
    ksqi_threshold: float | None = None,
    tau_arr: float = TAU_ARR_FINAL,
    tau_noise: float = TAU_NOISE_FINAL,
) -> pd.DataFrame:
    frame = windows.copy()
    frame["source"] = [record_source(int(r)) for r in frame["record_id"]]
    noise = predicted_noise_mask(
        frame["p_normal"].to_numpy(),
        frame["p_arr"].to_numpy(),
        frame["p_noise"].to_numpy(),
        tau_arr=tau_arr,
        tau_noise=tau_noise,
    )
    frame["predicted_noise"] = noise
    if ksqi_threshold is not None and "sqi_c_ksqi" in frame.columns:
        frame["sqi_mapped"] = [
            mapped_ksqi_score(float(v), threshold=ksqi_threshold)
            for v in frame["sqi_c_ksqi"].to_numpy(dtype=np.float64)
        ]
    else:
        frame["sqi_mapped"] = np.ones(len(frame), dtype=np.float64)
    return frame


def filter_source(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if source == "all":
        return frame
    if source not in {"AFDB", "MIT-BIH"}:
        raise ValueError(f"Unsupported source filter: {source}")
    return frame.loc[frame["source"] == source].copy()


def evaluate_grid_on_frame(
    frame: pd.DataFrame,
    *,
    split: str,
    source: str,
    thetas: Sequence[float] = THETA_GRID,
    ks: Sequence[int] = K_GRID,
    sqi_modes: Sequence[str] = SQI_MODES,
) -> pd.DataFrame:
    subset = filter_source(frame, source)
    rows: list[dict[str, object]] = []
    for theta in thetas:
        for k in ks:
            for sqi_mode in sqi_modes:
                sqi_barrier = sqi_mode == "pre_filter_ksqi"
                bundles: list[ReplayBundle] = []
                for rid, group in subset.groupby("record_id", sort=False):
                    g = group.sort_values("window_start", kind="mergesort")
                    sqi_vals = (
                        g["sqi_mapped"].to_numpy(dtype=np.float64)
                        if sqi_barrier
                        else np.ones(len(g), dtype=np.float64)
                    )
                    bundles.append(
                        replay_record(
                            int(rid),
                            g["window_start"].tolist(),
                            g["fs"].tolist(),
                            g["y_true"].tolist(),
                            g["p_arr"].tolist(),
                            g["predicted_noise"].tolist(),
                            sqi_vals.tolist(),
                            k=int(k),
                            theta=float(theta),
                            sqi_barrier=sqi_barrier,
                        )
                    )
                stats = summarize_replay(bundles, k=int(k))
                rows.append(
                    {
                        "split": split,
                        "source": source,
                        "theta": float(theta),
                        "k": int(k),
                        "sqi_mode": sqi_mode,
                        **stats,
                    }
                )
    return pd.DataFrame(rows)


def replay_bundles_for_frame(
    frame: pd.DataFrame,
    *,
    theta: float,
    k: int,
    sqi_mode: str = BASELINE_SQI_MODE,
    step_sec: float = STEP_SEC,
) -> tuple[list[str], list[ReplayBundle]]:
    sqi_barrier = sqi_mode == "pre_filter_ksqi"
    patient_groups: list[str] = []
    bundles: list[ReplayBundle] = []
    for rid, group in frame.groupby("record_id", sort=False):
        g = group.sort_values("window_start", kind="mergesort")
        pg = (
            str(g["patient_group"].iloc[0])
            if "patient_group" in g.columns
            else decode_record(int(rid)).patient_group
        )
        sqi_vals = (
            g["sqi_mapped"].to_numpy(dtype=np.float64)
            if sqi_barrier
            else np.ones(len(g), dtype=np.float64)
        )
        bundles.append(
            replay_record(
                int(rid),
                g["window_start"].tolist(),
                g["fs"].tolist(),
                g["y_true"].tolist(),
                g["p_arr"].tolist(),
                g["predicted_noise"].tolist(),
                sqi_vals.tolist(),
                k=int(k),
                theta=float(theta),
                sqi_barrier=sqi_barrier,
            )
        )
        patient_groups.append(pg)
    return patient_groups, bundles


def evaluate_event_grid_on_frame(
    frame: pd.DataFrame,
    *,
    split: str,
    source: str,
    thetas: Sequence[float] = THETA_GRID,
    ks: Sequence[int] = K_GRID,
    sqi_modes: Sequence[str] = (BASELINE_SQI_MODE,),
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
    step_sec: float = STEP_SEC,
) -> pd.DataFrame:
    subset = filter_source(frame, source)
    rows: list[dict[str, object]] = []
    for theta in thetas:
        for k in ks:
            for sqi_mode in sqi_modes:
                _, bundles = replay_bundles_for_frame(
                    subset,
                    theta=float(theta),
                    k=int(k),
                    sqi_mode=sqi_mode,
                    step_sec=step_sec,
                )
                stats = summarize_event_replay(
                    bundles,
                    k=int(k),
                    merge_gap_sec=merge_gap_sec,
                    step_sec=step_sec,
                )
                rows.append(
                    {
                        "split": split,
                        "source": source,
                        "theta": float(theta),
                        "k": int(k),
                        "sqi_mode": sqi_mode,
                        **stats,
                    }
                )
    return pd.DataFrame(rows)


def select_event_operating_point(
    oof_all: pd.DataFrame,
    *,
    baseline_theta: float = BASELINE_THETA,
    baseline_k: int = BASELINE_K,
    baseline_sqi_mode: str = BASELINE_SQI_MODE,
    rule_file: Path = DEFAULT_SELECTION_RULE,
) -> dict[str, object]:
    grid = oof_all.loc[
        (oof_all["split"] == "oof") & (oof_all["source"] == "all")
    ].copy()
    if grid.empty:
        raise ValueError("No OOF/all rows for event operating-point selection")

    base_rows = grid.loc[
        (np.isclose(grid["theta"].astype(float), float(baseline_theta)))
        & (grid["k"].astype(int) == int(baseline_k))
        & (grid["sqi_mode"] == baseline_sqi_mode)
    ]
    if base_rows.empty:
        raise ValueError(
            f"Baseline point (theta={baseline_theta}, k={baseline_k}, "
            f"sqi_mode={baseline_sqi_mode}) missing from OOF grid"
        )
    base = base_rows.iloc[0]
    base_sens = float(base["episode_sensitivity"])

    candidates = grid.loc[grid["episode_sensitivity"] >= base_sens - 1e-12].copy()
    ranked = candidates.sort_values(
        by=["false_events_per_hour", "episode_sensitivity", "k", "theta"],
        ascending=[True, False, True, False],
        kind="mergesort",
    )
    chosen = ranked.iloc[0]

    return {
        "selected": True,
        "selection_split": "oof",
        "selection_source": "all",
        "rule_file": str(rule_file),
        "merge_gap_sec": float(chosen["merge_gap_sec"]),
        "baseline": {
            "theta": float(baseline_theta),
            "k": int(baseline_k),
            "sqi_mode": baseline_sqi_mode,
            "oof_episode_sensitivity": base_sens,
            "oof_false_alerts_per_hour": float(base["false_alerts_per_hour"]),
            "oof_false_events_per_hour": float(base["false_events_per_hour"]),
            "oof_n_alerts": int(base["n_alerts"]),
            "oof_n_events": int(base["n_events"]),
        },
        "theta": float(chosen["theta"]),
        "k": int(chosen["k"]),
        "sqi_mode": str(chosen["sqi_mode"]),
        "oof_episode_sensitivity": float(chosen["episode_sensitivity"]),
        "oof_false_alerts_per_hour": float(chosen["false_alerts_per_hour"]),
        "oof_false_events_per_hour": float(chosen["false_events_per_hour"]),
        "oof_n_alerts": int(chosen["n_alerts"]),
        "oof_n_events": int(chosen["n_events"]),
        "oof_events_per_episode": float(chosen["events_per_episode"]),
        "oof_latency_median_sec": float(chosen["latency_median_sec"]),
        "oof_latency_p90_sec": float(chosen["latency_p90_sec"]),
        "oof_false_events_total_duration_sec": float(
            chosen["false_events_total_duration_sec"]
        ),
        "oof_n_events_started_before_episode": int(
            chosen["n_events_started_before_episode"]
        ),
    }


def _bundle_group_stats(
    patient_groups: Sequence[str],
    bundles: Sequence[ReplayBundle],
    groups: Sequence[str],
    *,
    merge_gap_sec: float,
    step_sec: float,
) -> dict[str, np.ndarray]:
    idx = {g: i for i, g in enumerate(groups)}
    m = len(groups)
    n_ep = np.zeros(m, dtype=np.float64)
    n_det = np.zeros(m, dtype=np.float64)
    n_fa = np.zeros(m, dtype=np.float64)
    n_fe = np.zeros(m, dtype=np.float64)
    hours = np.zeros(m, dtype=np.float64)
    for pg, bundle in zip(patient_groups, bundles):
        gi = idx[pg]
        hours[gi] += (bundle.n_windows * float(step_sec)) / 3600.0
        n_ep[gi] += len(bundle.episodes)
        for ep in bundle.episodes:
            if any(ep.start_idx <= a.trigger_pos <= ep.end_idx for a in bundle.alerts):
                n_det[gi] += 1.0
        n_fa[gi] += sum(1 for a in bundle.alerts if not a.in_episode)
        events = group_alert_events(bundle.alerts, merge_gap_sec=merge_gap_sec)
        n_fe[gi] += sum(1 for ev in events if ev.is_false)
    return {
        "n_episodes": n_ep,
        "n_detected": n_det,
        "n_false_alerts": n_fa,
        "n_false_events": n_fe,
        "hours": hours,
    }


def bootstrap_event_comparison(
    frame: pd.DataFrame,
    *,
    cand_theta: float,
    cand_k: int,
    base_theta: float = BASELINE_THETA,
    base_k: int = BASELINE_K,
    sqi_mode: str = BASELINE_SQI_MODE,
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
    step_sec: float = STEP_SEC,
    n_boot: int = BOOTSTRAP_SAMPLES_DEFAULT,
    seed: int = BOOTSTRAP_SEED_DEFAULT,
    split: str = "oof",
    source: str = "all",
    cand_frame: pd.DataFrame | None = None,
    label: str = "cand_vs_base",
) -> list[dict[str, object]]:
    base_pg, base_bundles = replay_bundles_for_frame(
        frame, theta=base_theta, k=base_k, sqi_mode=sqi_mode, step_sec=step_sec
    )
    other_frame = cand_frame if cand_frame is not None else frame
    cand_pg, cand_bundles = replay_bundles_for_frame(
        other_frame, theta=cand_theta, k=cand_k, sqi_mode=sqi_mode, step_sec=step_sec
    )
    groups = sorted(set(base_pg) | set(cand_pg))
    base_g = _bundle_group_stats(
        base_pg, base_bundles, groups, merge_gap_sec=merge_gap_sec, step_sec=step_sec
    )
    cand_g = _bundle_group_stats(
        cand_pg, cand_bundles, groups, merge_gap_sec=merge_gap_sec, step_sec=step_sec
    )

    def _ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else float("nan")

    base_sens_pt = _ratio(float(base_g["n_detected"].sum()), float(base_g["n_episodes"].sum()))
    cand_sens_pt = _ratio(float(cand_g["n_detected"].sum()), float(cand_g["n_episodes"].sum()))
    base_fa_pt = _ratio(float(base_g["n_false_alerts"].sum()), float(base_g["hours"].sum()))
    cand_fa_pt = _ratio(float(cand_g["n_false_alerts"].sum()), float(cand_g["hours"].sum()))
    base_fe_pt = _ratio(float(base_g["n_false_events"].sum()), float(base_g["hours"].sum()))
    cand_fe_pt = _ratio(float(cand_g["n_false_events"].sum()), float(cand_g["hours"].sum()))

    rng = np.random.default_rng(seed)
    m = len(groups)
    d_sens = np.empty(n_boot, dtype=np.float64)
    d_fa = np.empty(n_boot, dtype=np.float64)
    d_fe = np.empty(n_boot, dtype=np.float64)
    r_fe = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m).astype(np.float64)
        b_ep = float(np.dot(counts, base_g["n_episodes"]))
        c_ep = float(np.dot(counts, cand_g["n_episodes"]))
        b_h = float(np.dot(counts, base_g["hours"]))
        c_h = float(np.dot(counts, cand_g["hours"]))
        b_sens = _ratio(float(np.dot(counts, base_g["n_detected"])), b_ep)
        c_sens = _ratio(float(np.dot(counts, cand_g["n_detected"])), c_ep)
        b_fa = _ratio(float(np.dot(counts, base_g["n_false_alerts"])), b_h)
        c_fa = _ratio(float(np.dot(counts, cand_g["n_false_alerts"])), c_h)
        b_fe = _ratio(float(np.dot(counts, base_g["n_false_events"])), b_h)
        c_fe = _ratio(float(np.dot(counts, cand_g["n_false_events"])), c_h)
        d_sens[b] = c_sens - b_sens
        d_fa[b] = c_fa - b_fa
        d_fe[b] = c_fe - b_fe
        r_fe[b] = _ratio(c_fe, b_fe)

    specs = (
        ("delta_episode_sensitivity", cand_sens_pt - base_sens_pt, d_sens, 0.0),
        ("delta_false_events_per_hour", cand_fe_pt - base_fe_pt, d_fe, 0.0),
        ("ratio_false_events_per_hour", _ratio(cand_fe_pt, base_fe_pt), r_fe, 1.0),
        ("delta_false_alerts_per_hour", cand_fa_pt - base_fa_pt, d_fa, 0.0),
    )
    rows: list[dict[str, object]] = []
    for metric, pt, arr, null_val in specs:
        finite = arr[np.isfinite(arr)]
        if finite.size:
            ci_lo, ci_hi = np.quantile(finite, [0.025, 0.975])
            boot_mean = float(np.mean(finite))
            includes_null = bool(ci_lo <= null_val <= ci_hi)
        else:
            ci_lo = ci_hi = boot_mean = float("nan")
            includes_null = True
        rows.append(
            {
                "comparison": label,
                "split": split,
                "source": source,
                "n_patient_groups": m,
                "n_boot": int(n_boot),
                "seed": int(seed),
                "metric": metric,
                "point_estimate": float(pt),
                "bootstrap_mean": boot_mean,
                "ci_low_95": float(ci_lo),
                "ci_high_95": float(ci_hi),
                "includes_null": includes_null,
                "base_theta": float(base_theta),
                "base_k": int(base_k),
                "cand_theta": float(cand_theta),
                "cand_k": int(cand_k),
                "merge_gap_sec": float(merge_gap_sec),
            }
        )
    return rows


def select_operating_point(oof_all: pd.DataFrame) -> dict[str, object]:
    grid = oof_all.loc[
        (oof_all["split"] == "oof") & (oof_all["source"] == "all")
    ].copy()
    if grid.empty:
        raise ValueError("No OOF/all rows for operating-point selection")

    candidates = grid.loc[grid["episode_sensitivity"] >= 0.90].copy()
    if candidates.empty:
        ranked = grid.sort_values(
            by=["episode_sensitivity", "false_alerts_per_hour", "k", "theta"],
            ascending=[False, True, True, False],
            kind="mergesort",
        )
        best = ranked.iloc[0]
        return {
            "selected": False,
            "constraint_met": False,
            "reason": "No OOF/all point reached episode sensitivity >= 0.90",
            "diagnostic_theta": float(best["theta"]),
            "diagnostic_k": int(best["k"]),
            "diagnostic_sqi_mode": str(best["sqi_mode"]),
            "diagnostic_episode_sensitivity": float(best["episode_sensitivity"]),
            "diagnostic_false_alerts_per_hour": float(best["false_alerts_per_hour"]),
        }

    candidates = candidates.copy()
    candidates["_sqi_rank"] = candidates["sqi_mode"].map(
        {"pre_filter_ksqi": 0, "none": 1}
    ).fillna(2)
    ranked = candidates.sort_values(
        by=["false_alerts_per_hour", "k", "theta", "_sqi_rank"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    chosen = ranked.iloc[0]

    return {
        "selected": True,
        "constraint_met": True,
        "theta": float(chosen["theta"]),
        "k": int(chosen["k"]),
        "sqi_mode": str(chosen["sqi_mode"]),
        "oof_episode_sensitivity": float(chosen["episode_sensitivity"]),
        "oof_false_alerts_per_hour": float(chosen["false_alerts_per_hour"]),
        "oof_ppv": float(chosen["ppv"]),
        "oof_latency_median_sec": float(chosen["latency_median_sec"]),
        "oof_latency_p90_sec": float(chosen["latency_p90_sec"]),
        "selection_split": "oof",
        "selection_source": "all",
        "rule_file": str(DEFAULT_SELECTION_RULE),
    }


def latency_rows_for_point(
    frame: pd.DataFrame,
    *,
    split: str,
    theta: float,
    k: int,
    sqi_mode: str,
) -> pd.DataFrame:
    subset = filter_source(frame, "all")
    sqi_barrier = sqi_mode == "pre_filter_ksqi"
    rows: list[dict[str, object]] = []
    ep_id = 0
    for rid, group in subset.groupby("record_id", sort=False):
        g = group.sort_values("window_start", kind="mergesort")
        sqi_vals = (
            g["sqi_mapped"].to_numpy(dtype=np.float64)
            if sqi_barrier
            else np.ones(len(g), dtype=np.float64)
        )
        bundle = replay_record(
            int(rid),
            g["window_start"].tolist(),
            g["fs"].tolist(),
            g["y_true"].tolist(),
            g["p_arr"].tolist(),
            g["predicted_noise"].tolist(),
            sqi_vals.tolist(),
            k=int(k),
            theta=float(theta),
            sqi_barrier=sqi_barrier,
        )
        for ep in bundle.episodes:
            first = next(
                (
                    a
                    for a in bundle.alerts
                    if ep.start_idx <= a.trigger_pos <= ep.end_idx
                ),
                None,
            )
            latency = float(first.t_alert_sec - ep.t0_sec) if first else float("nan")
            rows.append(
                {
                    "split": split,
                    "source": "all",
                    "record_id": int(rid),
                    "episode_id": ep_id,
                    "episode_t0_sec": ep.t0_sec,
                    "detected": first is not None,
                    "latency_sec": latency,
                    "theta": float(theta),
                    "k": int(k),
                    "sqi_mode": sqi_mode,
                }
            )
            ep_id += 1
    return pd.DataFrame(rows)


def plot_sens_vs_fa(metrics: pd.DataFrame, operating: dict[str, object], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    oof = metrics.loc[(metrics["split"] == "oof") & (metrics["source"] == "all")]
    for sqi_mode, marker in (("none", "o"), ("pre_filter_ksqi", "s")):
        sub = oof.loc[oof["sqi_mode"] == sqi_mode]
        ax.scatter(
            sub["false_alerts_per_hour"],
            sub["episode_sensitivity"],
            marker=marker,
            label=sqi_mode,
            alpha=0.85,
        )
    if operating.get("selected"):
        ax.scatter(
            [operating["oof_false_alerts_per_hour"]],
            [operating["oof_episode_sensitivity"]],
            marker="*",
            s=220,
            c="black",
            label="OOF selected",
            zorder=5,
        )
    ax.axhline(0.90, color="gray", linestyle="--", linewidth=1, label="sens ≥ 0.90")
    ax.set_xlabel("False alerts / hour (replayed record time)")
    ax.set_ylabel("Episode sensitivity")
    ax.set_title("OOF alarm grid (source=all)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_latency_hist(latency: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for split, color in (("oof", "#1f77b4"), ("test", "#ff7f0e")):
        vals = latency.loc[
            (latency["split"] == split) & latency["detected"], "latency_sec"
        ].dropna()
        if len(vals) == 0:
            continue
        ax.hist(vals, bins=20, alpha=0.5, label=f"{split} (n={len(vals)})", color=color)
    ax.set_xlabel("Detection latency (s)")
    ax.set_ylabel("Episodes")
    ax.set_title("Latency at selected operating point (source=all)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_readme(
    path: Path,
    *,
    operating: dict[str, object],
    metrics: pd.DataFrame,
) -> None:
    def row(split: str, source: str) -> pd.Series | None:
        if not operating.get("selected"):
            return None
        hit = metrics.loc[
            (metrics["split"] == split)
            & (metrics["source"] == source)
            & (metrics["theta"] == operating["theta"])
            & (metrics["k"] == operating["k"])
            & (metrics["sqi_mode"] == operating["sqi_mode"])
        ]
        return hit.iloc[0] if len(hit) else None

    lines = [
        "# Чесні метрики тривог (Сесія 4)",
        "",
        "Офлайн-повтор автомата ризику на збережених ймовірностях FINAL_CONFIG",
        "(seed 42, `no_attention`). Нового інференсу немає. Крок вікна в коді —",
        "**2 с** (`preprocess_data.STEP_SEC`).",
        "",
    ]
    if operating.get("selected"):
        lines.extend(
            [
                "## Робоча точка (обрана лише на OOF, source=all)",
                "",
                f"- θ_pat = `{operating['theta']}`, K = `{operating['k']}`, "
                f"SQI = `{operating['sqi_mode']}`",
                f"- OOF: чутливість епізодів = `{operating['oof_episode_sensitivity']:.4f}`, "
                f"хибні/год = `{operating['oof_false_alerts_per_hour']:.4f}`, "
                f"PPV = `{operating['oof_ppv']:.4f}`, "
                f"затримка median/p90 = `{operating['oof_latency_median_sec']:.2f}` / "
                f"`{operating['oof_latency_p90_sec']:.2f}` с",
                "",
            ]
        )
        test_all = row("test", "all")
        if test_all is not None:
            lines.extend(
                [
                    "### Тест (source=all) — лише звіт",
                    "",
                    f"- чутливість = `{float(test_all['episode_sensitivity']):.4f}`",
                    f"- хибні/год = `{float(test_all['false_alerts_per_hour']):.4f}`",
                    f"- PPV = `{float(test_all['ppv']):.4f}`",
                    f"- затримка median/p90 = `{float(test_all['latency_median_sec']):.2f}` / "
                    f"`{float(test_all['latency_p90_sec']):.2f}` с",
                    "",
                ]
            )
        for split in ("oof", "test"):
            afdb = row(split, "AFDB")
            if afdb is None:
                continue
            lines.extend(
                [
                    f"### AFDB ({split}) — епізоди фібриляції",
                    "",
                    f"- чутливість = `{float(afdb['episode_sensitivity']):.4f}`",
                    f"- хибні/год = `{float(afdb['false_alerts_per_hour']):.4f}`",
                    f"- затримка median/p90 = `{float(afdb['latency_median_sec']):.2f}` / "
                    f"`{float(afdb['latency_p90_sec']):.2f}` с",
                    "",
                ]
            )
    else:
        th = operating.get("diagnostic_theta")
        kk = operating.get("diagnostic_k")
        sm = operating.get("diagnostic_sqi_mode")
        lines.extend(
            [
                "## Робоча точка не обрана",
                "",
                "Обмеження чутливості ≥ 0.90 на OOF/all не виконане; правило не",
                "послаблювалось. Діагностична точка (макс. OOF чутливість → мін.",
                f"FA/год → менше K): θ=`{th}`, K=`{kk}`, SQI=`{sm}`, "
                f"OOF sens=`{operating.get('diagnostic_episode_sensitivity')}`, "
                f"OOF FA/год=`{operating.get('diagnostic_false_alerts_per_hour')}`.",
                "",
            ]
        )
        for split in ("oof", "test"):
            for source in ("all", "AFDB"):
                hit = metrics.loc[
                    (metrics["split"] == split)
                    & (metrics["source"] == source)
                    & (metrics["theta"] == th)
                    & (metrics["k"] == kk)
                    & (metrics["sqi_mode"] == sm)
                ]
                if hit.empty:
                    continue
                x = hit.iloc[0]
                title = (
                    f"### Діагностика {split} / {source}"
                    + (" (епізоди фібриляції)" if source == "AFDB" else "")
                )
                lines.extend(
                    [
                        title,
                        "",
                        f"- чутливість = `{float(x['episode_sensitivity']):.4f}`",
                        f"- хибні/год = `{float(x['false_alerts_per_hour']):.4f}`",
                        f"- затримка median/p90 = `{float(x['latency_median_sec']):.2f}` / "
                        f"`{float(x['latency_p90_sec']):.2f}` с",
                        "",
                    ]
                )

    lines.extend(
        [
            "## Обмеження (обов’язково)",
            "",
            "- Шум у даних штучний (суміші NSTDB).",
            "- Дедуплікація повторних тривог не реалізована (refractory немає) — обмеження.",
            "- Офлайн-повтор використовує пороги класифікатора **0.10/0.70** (FINAL_CONFIG),",
            "  а прод-код досі **0.50/0.50**. Метрики описують офлайн-конфігурацію, не",
            "  розгорнуту систему.",
            "- «Година» = n_вікон × 2 / 3600 — година **відтвореного запису**. Тест містить",
            "  синтетичні шумові вікна і не є безперервним записом, тому FA/год не є",
            "  реальною клінічною частотою хибних тривог.",
            "- «Епізод» = серія вікон із часткою аритмії ≥ 0.05 за правилом розмітки;",
            "  короткі одиночні екстрасистоли теж дають «епізод». Це занижує чутливість і",
            "  не еквівалентно епізоду фібриляції. Анотації ритму PhysioNet не читались.",
            "- Затримку «сенсор → екран» не вимірювали (потрібен Docker); не вигадувати її",
            "  і не відтворювати «98 тривог за 14,85 хв».",
            "",
            "## Файли",
            "",
            "- `alarm_metrics.csv`, `latency.csv`, `operating_point.json`",
            "- `sens_vs_false_per_hour.png`, `latency_hist.png`",
            "- `facts.md`, `selection_rule.md`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--selection-rule",
        type=Path,
        default=DEFAULT_SELECTION_RULE,
    )
    p.add_argument(
        "--windows-oof",
        type=Path,
        default=Path("results_new/sqi/windows_oof.parquet"),
    )
    p.add_argument(
        "--windows-test",
        type=Path,
        default=Path("results_new/sqi/windows_test.parquet"),
    )
    p.add_argument(
        "--oof-preds",
        type=Path,
        default=Path(
            "results_new/ablation/runs/no_attention/seed_42/oof_predictions.parquet"
        ),
    )
    p.add_argument(
        "--test-preds",
        type=Path,
        default=Path(
            "results_new/ablation/runs/no_attention/seed_42/test_predictions.parquet"
        ),
    )
    p.add_argument("--alignment", type=Path, default=DEFAULT_KSQI_ALIGNMENT)
    p.add_argument(
        "--event-mode",
        action="store_true",
        help="Run event-grouped alarm grid evaluation and paired patient bootstrap.",
    )
    p.add_argument("--merge-gap-sec", type=float, default=DEFAULT_MERGE_GAP_SEC)
    p.add_argument(
        "--sqi-modes",
        nargs="+",
        default=list(SQI_MODES),
        choices=list(SQI_MODES),
    )
    p.add_argument("--tau-arr", type=float, default=TAU_ARR_FINAL)
    p.add_argument("--tau-noise", type=float, default=TAU_NOISE_FINAL)
    p.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES_DEFAULT)
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED_DEFAULT)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if not args.selection_rule.is_file():
        raise FileNotFoundError(
            f"Selection rule must exist before evaluation: {args.selection_rule}"
        )

    need_ksqi = "pre_filter_ksqi" in args.sqi_modes
    ksqi_thr = load_ksqi_threshold(args.alignment) if need_ksqi else None
    if ksqi_thr is not None:
        logger.info("kSQI Youden threshold (OOF): %s", ksqi_thr)

    oof_windows = pd.read_parquet(args.windows_oof)
    test_windows = pd.read_parquet(args.windows_test)
    verify_alignment(oof_windows, pd.read_parquet(args.oof_preds), label="oof")
    verify_alignment(test_windows, pd.read_parquet(args.test_preds), label="test")
    if len(test_windows) != 29078:
        raise ValueError(f"Expected 29078 test windows, got {len(test_windows)}")

    oof = prepare_frame(
        oof_windows,
        ksqi_threshold=ksqi_thr,
        tau_arr=args.tau_arr,
        tau_noise=args.tau_noise,
    )
    test = prepare_frame(
        test_windows,
        ksqi_threshold=ksqi_thr,
        tau_arr=args.tau_arr,
        tau_noise=args.tau_noise,
    )

    if args.event_mode:
        sqi_modes = tuple(args.sqi_modes)
        if not args.event_mode or sqi_modes == SQI_MODES:
            sqi_modes = (BASELINE_SQI_MODE,)
        logger.info(
            "Evaluating OOF event grid (merge_gap=%.1fs, sqi=%s)...",
            args.merge_gap_sec,
            sqi_modes,
        )
        oof_metrics = pd.concat(
            [
                evaluate_event_grid_on_frame(
                    oof,
                    split="oof",
                    source=source,
                    sqi_modes=sqi_modes,
                    merge_gap_sec=args.merge_gap_sec,
                )
                for source in REPORT_SOURCES
            ],
            ignore_index=True,
        )
        operating = select_event_operating_point(
            oof_metrics,
            baseline_theta=BASELINE_THETA,
            baseline_k=BASELINE_K,
            baseline_sqi_mode=BASELINE_SQI_MODE,
            rule_file=args.selection_rule,
        )
        op_path = out / "operating_point_events.json"
        op_path.write_text(
            json.dumps(operating, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        logger.info(
            "Wrote %s (selected theta=%.2f K=%d)",
            op_path,
            operating["theta"],
            operating["k"],
        )

        logger.info("Evaluating TEST event grid (confirmation only)...")
        test_metrics = pd.concat(
            [
                evaluate_event_grid_on_frame(
                    test,
                    split="test",
                    source=source,
                    sqi_modes=sqi_modes,
                    merge_gap_sec=args.merge_gap_sec,
                )
                for source in REPORT_SOURCES
            ],
            ignore_index=True,
        )
        metrics = pd.concat([oof_metrics, test_metrics], ignore_index=True)
        metrics_path = out / "event_metrics.csv"
        metrics.to_csv(metrics_path, index=False)
        logger.info("Wrote %s (%d rows)", metrics_path, len(metrics))

        boot_rows: list[dict[str, object]] = []
        cand_th = float(operating["theta"])
        cand_k = int(operating["k"])
        for split_name, frame in (("oof", oof), ("test", test)):
            for source in REPORT_SOURCES:
                sub = filter_source(frame, source)
                boot_rows.extend(
                    bootstrap_event_comparison(
                        sub,
                        cand_theta=cand_th,
                        cand_k=cand_k,
                        base_theta=BASELINE_THETA,
                        base_k=BASELINE_K,
                        sqi_mode=BASELINE_SQI_MODE,
                        merge_gap_sec=args.merge_gap_sec,
                        n_boot=args.bootstrap_samples,
                        seed=args.bootstrap_seed,
                        split=split_name,
                        source=source,
                        label=f"theta{cand_th:.2f}_K{cand_k}_vs_base_theta{BASELINE_THETA:.2f}_K{BASELINE_K}",
                    )
                )
        boot_path = out / "bootstrap_events.csv"
        pd.DataFrame(boot_rows).to_csv(boot_path, index=False)
        logger.info("Wrote %s (%d rows)", boot_path, len(boot_rows))
        return

    logger.info("Evaluating OOF grid (all + AFDB + MIT-BIH)...")
    oof_rows = []
    for source in REPORT_SOURCES:
        oof_rows.append(evaluate_grid_on_frame(oof, split="oof", source=source))
    oof_metrics = pd.concat(oof_rows, ignore_index=True)

    operating = select_operating_point(oof_metrics)
    op_path = out / "operating_point.json"
    op_path.write_text(json.dumps(operating, indent=2), encoding="utf-8")
    logger.info("Wrote %s (selected=%s)", op_path, operating.get("selected"))

    logger.info("Evaluating TEST grid (report only)...")
    test_rows = []
    for source in REPORT_SOURCES:
        test_rows.append(evaluate_grid_on_frame(test, split="test", source=source))
    test_metrics = pd.concat(test_rows, ignore_index=True)

    metrics = pd.concat([oof_metrics, test_metrics], ignore_index=True)
    metrics_path = out / "alarm_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    logger.info("Wrote %s (%d rows)", metrics_path, len(metrics))

    if operating.get("selected"):
        theta = float(operating["theta"])
        k = int(operating["k"])
        sqi_mode = str(operating["sqi_mode"])
        latency = pd.concat(
            [
                latency_rows_for_point(
                    oof, split="oof", theta=theta, k=k, sqi_mode=sqi_mode
                ),
                latency_rows_for_point(
                    test, split="test", theta=theta, k=k, sqi_mode=sqi_mode
                ),
            ],
            ignore_index=True,
        )
    else:
        theta = float(operating["diagnostic_theta"])
        k = int(operating["diagnostic_k"])
        sqi_mode = str(operating["diagnostic_sqi_mode"])
        latency = pd.concat(
            [
                latency_rows_for_point(
                    oof, split="oof", theta=theta, k=k, sqi_mode=sqi_mode
                ),
                latency_rows_for_point(
                    test, split="test", theta=theta, k=k, sqi_mode=sqi_mode
                ),
            ],
            ignore_index=True,
        )
    latency_path = out / "latency.csv"
    latency.to_csv(latency_path, index=False)

    plot_sens_vs_fa(metrics, operating, out / "sens_vs_false_per_hour.png")
    plot_latency_hist(latency, out / "latency_hist.png")
    write_readme(out / "README.md", operating=operating, metrics=metrics)
    logger.info("Done. Artifacts in %s", out)


if __name__ == "__main__":
    main()
