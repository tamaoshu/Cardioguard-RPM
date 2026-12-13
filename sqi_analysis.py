"""SQI variants, risk-automaton replay, and helpers for the Session-3 audit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis

from preprocess_data import FS_TARGET, STEP_SAMPLES, ZSCORE_EPS, zscore_normalize

# Production generator peak target (ai-dsp-service/app/generator.py).
MITBIH_TARGET_PEAK: float = 1.5
SQI_THRESHOLD: float = 0.45
DEFAULT_THETA: float = 0.70
DEFAULT_PRE_ALERT_FLOOR: float = 0.35
EPS: float = 1e-8

RiskStatus = Literal["UNRELIABLE", "NORMAL", "PRE_ALERT", "CRITICAL"]


def peak_normalize(signal: np.ndarray, target_peak: float = MITBIH_TARGET_PEAK) -> np.ndarray:
    """Match the production MIT-BIH amplitude scaling used by the live generator."""
    arr = np.asarray(signal, dtype=np.float64)
    demeaned = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(demeaned))) if demeaned.size else 0.0
    if peak < 1e-9:
        return demeaned
    return demeaned * (target_peak / peak)


def band_power_ratio(
    window: np.ndarray,
    *,
    fs: float = FS_TARGET,
    f_low: float = 0.5,
    f_high: float = 8.0,
) -> float:
    """Welch power fraction in ``[f_low, f_high]`` without the amplitude hard-zero."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16 or not np.isfinite(arr).all():
        return 0.0
    nperseg = min(256, arr.size)
    freqs, power = welch(arr, fs=fs, nperseg=nperseg)
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    band = float(np.sum(power[(freqs >= f_low) & (freqs <= f_high)]))
    return float(np.clip(band / total, 0.0, 1.0))


def compute_sqi_with_clip(
    window: np.ndarray,
    *,
    fs: float = FS_TARGET,
    f_low: float = 0.5,
    f_high: float = 8.0,
    amplitude_clip: float = 5.0,
) -> float:
    """Replica of ``ai-dsp-service.app.dsp_pipeline.compute_sqi`` (formula 2.2)."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16:
        return 0.0
    if not np.isfinite(arr).all():
        return 0.0
    if float(np.max(np.abs(arr))) >= amplitude_clip:
        return 0.0
    return band_power_ratio(arr, fs=fs, f_low=f_low, f_high=f_high)


def compute_ksqi(window: np.ndarray) -> float:
    """Kurtosis-based SQI (Fisher definition; normal ≈ 0)."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16 or not np.isfinite(arr).all():
        return 0.0
    if float(np.std(arr)) < EPS:
        return 0.0
    return float(kurtosis(arr, fisher=True, bias=False))


def expected_step_orig(fs: int) -> int:
    """Nominal original-sample stride between consecutive 2 s hops."""
    return int(np.rint(STEP_SAMPLES * float(fs) / float(FS_TARGET)))


def orig_to_start100(window_start: int, fs: int, burn_in: int = 200) -> int:
    return int(np.rint(window_start * FS_TARGET / float(fs))) - int(burn_in)


def classify_risk(
    p_arrhythmia: float,
    sqi: float,
    *,
    sqi_barrier: bool,
    sqi_min: float = SQI_THRESHOLD,
    theta: float = DEFAULT_THETA,
    pre_alert_floor: float = DEFAULT_PRE_ALERT_FLOOR,
) -> RiskStatus:
    """Mirror ``AlertService.classifyRisk`` (Java) plus optional SQI gate."""
    if sqi_barrier and float(sqi) < float(sqi_min):
        return "UNRELIABLE"
    if float(p_arrhythmia) < float(pre_alert_floor):
        return "NORMAL"
    if float(p_arrhythmia) < float(theta):
        return "PRE_ALERT"
    return "CRITICAL"


@dataclass(frozen=True)
class AlertReplayResult:
    false_noise_alerts: int
    total_alerts: int
    windows: int
    critical_windows: int


def replay_false_noise_alerts(
    window_starts: Sequence[int],
    fs_values: Sequence[int],
    y_true: Sequence[int],
    p_arr: Sequence[float],
    sqi: Sequence[float],
    *,
    k: int,
    sqi_barrier: bool,
    sqi_min: float = SQI_THRESHOLD,
    theta: float = DEFAULT_THETA,
    pre_alert_floor: float = DEFAULT_PRE_ALERT_FLOOR,
    noise_label: int = 2,
) -> AlertReplayResult:
    """Replay consecutive-CRITICAL logic on one record stream.

    A false Noise alert fires when the automaton persists an alert (streak reaches
    ``k``) and every window in that streak has ``y_true == Noise``. Gaps larger
    than one expected hop reset the streak, matching non-contiguous streaming.
    After a persisted alert the streak resets (Java ``counter.set(0)``).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    n = len(window_starts)
    if not (
        n
        == len(fs_values)
        == len(y_true)
        == len(p_arr)
        == len(sqi)
    ):
        raise ValueError("All stream arrays must have equal length")

    order = np.argsort(np.asarray(window_starts, dtype=np.int64), kind="mergesort")
    streak_indices: list[int] = []
    false_alerts = 0
    total_alerts = 0
    critical_windows = 0
    prev_start: int | None = None
    prev_fs: int | None = None

    for pos in order:
        start = int(window_starts[pos])
        fs = int(fs_values[pos])
        if prev_start is not None and prev_fs is not None:
            if fs != prev_fs or start != prev_start + expected_step_orig(fs):
                streak_indices = []
        risk = classify_risk(
            float(p_arr[pos]),
            float(sqi[pos]),
            sqi_barrier=sqi_barrier,
            sqi_min=sqi_min,
            theta=theta,
            pre_alert_floor=pre_alert_floor,
        )
        if risk == "CRITICAL":
            critical_windows += 1
            streak_indices.append(int(pos))
            if len(streak_indices) >= k:
                total_alerts += 1
                recent = streak_indices[-k:]
                if all(int(y_true[i]) == noise_label for i in recent):
                    false_alerts += 1
                streak_indices = []
        else:
            streak_indices = []
        prev_start = start
        prev_fs = fs

    return AlertReplayResult(
        false_noise_alerts=false_alerts,
        total_alerts=total_alerts,
        windows=n,
        critical_windows=critical_windows,
    )


def youden_threshold(scores: np.ndarray, y_noise: np.ndarray) -> float:
    """Pick a single threshold on OOF only (Noise positive) via Youden's J."""
    from sklearn.metrics import roc_curve

    scores = np.asarray(scores, dtype=np.float64)
    y_noise = np.asarray(y_noise, dtype=np.int64)
    if scores.shape != y_noise.shape:
        raise ValueError("scores and y_noise shape mismatch")
    if np.unique(y_noise).size < 2:
        return float(np.median(scores))
    fpr, tpr, thresholds = roc_curve(y_noise, scores)
    j = tpr - fpr
    best = int(np.argmax(j))
    return float(thresholds[best])


def noise_roc_auc(scores: np.ndarray, y_true: np.ndarray, *, noise_label: int = 2) -> float:
    from sklearn.metrics import roc_auc_score

    y_noise = (np.asarray(y_true) == noise_label).astype(np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if np.unique(y_noise).size < 2:
        return float("nan")
    # Higher score = better quality; Noise should score lower → use -score.
    return float(roc_auc_score(y_noise, -scores))


def alignment_correlation(filtered_window: np.ndarray, stored_x: np.ndarray) -> float:
    zn = zscore_normalize(filtered_window, eps=ZSCORE_EPS)
    a = np.asarray(zn, dtype=np.float64)
    b = np.asarray(stored_x, dtype=np.float64)
    if a.shape != b.shape or a.size < 2:
        return float("nan")
    if float(np.std(a)) < EPS or float(np.std(b)) < EPS:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
