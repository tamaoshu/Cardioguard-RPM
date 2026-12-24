from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Final, Literal, Sequence

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi, sosfiltfilt, welch
from scipy.stats import kurtosis

FS: Final[int] = 100
ORDER: Final[int] = 4
DISPLAY_ORDER: Final[int] = 2
F_LOW: Final[float] = 0.5
# Модель / тренувальна смуга (повинна бути зіставлена з preprocess_data.F_HIGH).
F_HIGH: Final[float] = 8.0
# Ширша смуга лише для перегляду осцилографа (кращий QRS); не використовується для інференсу.
F_HIGH_DISPLAY: Final[float] = 40.0
EPS: Final[float] = 1e-8
WINDOW_SAMPLES: Final[int] = 1000
CAPACITY: Final[int] = 1400
INFERENCE_STEP: Final[int] = 100
TRANSIENT_SAMPLES: Final[int] = CAPACITY - WINDOW_SAMPLES
MS_PER_SAMPLE: Final[float] = 1000.0 / FS
PEAK_DISTANCE: Final[int] = 33
PEAK_HEIGHT: Final[float] = 0.5
SQI_THRESHOLD: Final[float] = 0.45
AMPLITUDE_CLIP: Final[float] = 5.0

SqiMode = Literal["post_filter", "pre_filter_ksqi"]
SQI_MODE_POST_FILTER: Final[SqiMode] = "post_filter"
SQI_MODE_PRE_FILTER_KSQI: Final[SqiMode] = "pre_filter_ksqi"
KSQI_THRESHOLD_OOF: Final[float] = 1.9936138513636577

def design_bandpass_sos(
    fs: float = FS,
    order: int = ORDER,
    f_low: float = F_LOW,
    f_high: float = F_HIGH,
) -> np.ndarray:
    
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    nyquist = fs / 2.0
    if not (0.0 < f_low < f_high < nyquist):
        raise ValueError(
            f"Require 0 < f_low < f_high < fs/2; got f_low={f_low}, "
            f"f_high={f_high}, nyquist={nyquist}"
        )
    sos = butter(
        N=order,
        Wn=[f_low, f_high],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return np.asarray(sos, dtype=np.float64)

def bandpass_filter(
    signal: np.ndarray,
    fs: float = FS,
    order: int = ORDER,
    f_low: float = F_LOW,
    f_high: float = F_HIGH,
    sos: np.ndarray | None = None,
) -> np.ndarray:
    
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D signal, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot filter an empty signal")
    if not np.isfinite(arr).all():
        raise ValueError("Signal contains NaN or Inf values")
    if arr.size < 15:
        raise ValueError(
            f"Signal length {arr.size} is too short for sosfiltfilt "
            f"(need at least 15 samples)"
        )
    coeffs = sos if sos is not None else design_bandpass_sos(fs, order, f_low, f_high)
    return sosfiltfilt(coeffs, arr)

def zscore_normalize(window: np.ndarray, eps: float = EPS) -> np.ndarray:
    
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D window, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot normalize an empty window")
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return (arr - mean) / (std + eps)

def compute_sqi(
    window: np.ndarray,
    fs: float = FS,
    f_low: float = F_LOW,
    f_high: float = F_HIGH,
    amplitude_clip: float = AMPLITUDE_CLIP,
) -> float:
    
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16:
        return 0.0
    if not np.isfinite(arr).all():
        return 0.0
    if float(np.max(np.abs(arr))) >= amplitude_clip:
        return 0.0

    nperseg = min(256, arr.size)
    freqs, power = welch(arr, fs=fs, nperseg=nperseg)
    total = float(np.sum(power))
    if total <= 0.0:
        return 0.0
    band_mask = (freqs >= f_low) & (freqs <= f_high)
    band = float(np.sum(power[band_mask]))
    return float(np.clip(band / total, 0.0, 1.0))


def compute_ksqi(window: np.ndarray) -> float:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 16:
        return 0.0
    if not np.isfinite(arr).all():
        return 0.0
    if float(np.std(arr)) < EPS:
        return 0.0
    return float(kurtosis(arr, fisher=True, bias=False))


def map_ksqi_to_quality_score(
    ksqi: float,
    *,
    threshold: float = KSQI_THRESHOLD_OOF,
) -> float:
    return 1.0 if float(ksqi) >= float(threshold) else 0.0


def resolve_sqi(
    *,
    raw_window: np.ndarray,
    filtered_window: np.ndarray,
    mode: SqiMode = SQI_MODE_POST_FILTER,
    ksqi_threshold: float = KSQI_THRESHOLD_OOF,
) -> float:
    if mode == SQI_MODE_PRE_FILTER_KSQI:
        return map_ksqi_to_quality_score(
            compute_ksqi(raw_window), threshold=ksqi_threshold
        )
    if mode != SQI_MODE_POST_FILTER:
        raise ValueError(f"Unknown sqi_mode: {mode!r}")
    return compute_sqi(filtered_window)

@dataclass(frozen=True)
class CardioMetrics:
    
    heart_rate_bpm: float
    rmssd_ms: float
    sdnn_ms: float
    pnn50_pct: float
    peaks: list[int]
    rr_intervals_ms: list[float]

def compute_cardio_metrics(window_1d: np.ndarray) -> CardioMetrics:
    
    arr = np.asarray(window_1d, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D window, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot compute metrics on an empty window")
    if not np.isfinite(arr).all():
        raise ValueError("window contains NaN or Inf values")

    peaks, _ = find_peaks(arr, distance=PEAK_DISTANCE, height=PEAK_HEIGHT)
    peak_list = [int(p) for p in peaks.tolist()]

    if peaks.size < 2:
        return CardioMetrics(
            heart_rate_bpm=0.0,
            rmssd_ms=0.0,
            sdnn_ms=0.0,
            pnn50_pct=0.0,
            peaks=peak_list,
            rr_intervals_ms=[],
        )

    rr = np.diff(peaks).astype(np.float64) * MS_PER_SAMPLE
    rr_list = [float(x) for x in rr.tolist()]
    heart_rate_bpm = float(60000.0 / np.mean(rr))

    if rr.size < 2:
        return CardioMetrics(
            heart_rate_bpm=heart_rate_bpm,
            rmssd_ms=0.0,
            sdnn_ms=0.0,
            pnn50_pct=0.0,
            peaks=peak_list,
            rr_intervals_ms=rr_list,
        )

    rmssd_ms = float(np.sqrt(np.sum(np.diff(rr) ** 2) / max(rr.size - 1, 1)))
    sdnn_ms = float(np.sqrt(np.sum((rr - np.mean(rr)) ** 2) / max(rr.size - 1, 1)))
    rr_diff = np.diff(rr)
    pnn50_pct = float(np.sum(np.abs(rr_diff) > 50.0) / len(rr_diff) * 100.0)

    return CardioMetrics(
        heart_rate_bpm=heart_rate_bpm,
        rmssd_ms=rmssd_ms,
        sdnn_ms=sdnn_ms,
        pnn50_pct=pnn50_pct,
        peaks=peak_list,
        rr_intervals_ms=rr_list,
    )

@dataclass(frozen=True)
class WindowResult:
    

    tensor: np.ndarray
    filtered_window: np.ndarray
    normalized_window: np.ndarray
    sqi: float
    metrics: CardioMetrics
    unreliable: bool

class ECGRingBuffer:
    

    def __init__(
        self,
        capacity: int = CAPACITY,
        *,
        sqi_mode: SqiMode = SQI_MODE_POST_FILTER,
        ksqi_threshold: float = KSQI_THRESHOLD_OOF,
        model_f_high: float = F_HIGH,
    ) -> None:
        if capacity < WINDOW_SAMPLES:
            raise ValueError(f"capacity must be >= {WINDOW_SAMPLES}, got {capacity}")
        if sqi_mode not in (SQI_MODE_POST_FILTER, SQI_MODE_PRE_FILTER_KSQI):
            raise ValueError(f"Unknown sqi_mode: {sqi_mode!r}")
        self._capacity: int = int(capacity)
        self._buf: deque[float] = deque(maxlen=self._capacity)
        self._samples_since_inference: int = 0
        self._lock: asyncio.Lock = asyncio.Lock()
        self._sqi_mode: SqiMode = sqi_mode
        self._ksqi_threshold: float = float(ksqi_threshold)
        self._model_f_high: float = float(model_f_high)
        # Опорна смуга 0.5–8 Гц ЗАВЖДИ для SQI, ЧСС, SDNN і RMSSD.
        self._sos: np.ndarray = design_bandpass_sos(
            fs=FS, order=ORDER, f_low=F_LOW, f_high=F_HIGH
        )
        # Окремий фільтр для входу моделі, якщо ONNX має ширшу смугу (напр. 0.5–40 Гц).
        self._sos_model: np.ndarray | None = (
            design_bandpass_sos(
                fs=FS, order=ORDER, f_low=F_LOW, f_high=self._model_f_high
            )
            if abs(self._model_f_high - F_HIGH) > 1e-6
            else None
        )
        self._sos_display: np.ndarray = design_bandpass_sos(
            fs=FS, order=DISPLAY_ORDER, f_low=F_LOW, f_high=F_HIGH_DISPLAY
        )
        self._display_zi_unit: np.ndarray = sosfilt_zi(self._sos_display)
        self._display_zi: np.ndarray | None = None

    async def reset_preview_state(self) -> None:
        async with self._lock:
            self._display_zi = None

    @property
    def capacity(self) -> int:
        
        return self._capacity

    @property
    def count(self) -> int:
        
        return len(self._buf)

    def is_ready(self) -> bool:
        
        return len(self._buf) >= self._capacity

    async def append_samples(self, samples: Sequence[float]) -> int:
        
        arr = np.asarray(list(samples), dtype=np.float64)
        if arr.size == 0:
            raise ValueError("samples must be non-empty")
        if arr.ndim != 1:
            raise ValueError(f"samples must be 1-D, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("samples contain NaN or Inf values")

        async with self._lock:
            self._buf.extend(arr.tolist())
            self._samples_since_inference += int(arr.size)
            return int(arr.size)

    async def consume_step(self, step: int = INFERENCE_STEP) -> bool:
        
        if step <= 0:
            raise ValueError(f"step must be positive, got {step}")
        async with self._lock:
            if not self.is_ready():
                return False
            if self._samples_since_inference < step:
                return False
            self._samples_since_inference = 0
            return True

    async def filter_chunk_preview(self, raw_chunk: Sequence[float]) -> list[float]:
        """Потіковий відфільтрований сигнал для перегляду (причинний sosfilt, 0.5–40 Гц, order=2).
            Інференс все ще використовує get_window_result з смугою тренування 0.5–8 Гц.
        """
        chunk = np.asarray(list(raw_chunk), dtype=np.float64)
        if chunk.ndim != 1:
            raise ValueError(f"raw_chunk must be 1-D, got shape {chunk.shape}")
        if chunk.size == 0:
            raise ValueError("raw_chunk must be non-empty")
        if not np.isfinite(chunk).all():
            raise ValueError("raw_chunk contains NaN or Inf values")

        async with self._lock:
            zi = (
                self._display_zi_unit * float(chunk[0])
                if self._display_zi is None
                else self._display_zi
            )
            filtered, self._display_zi = sosfilt(self._sos_display, chunk, zi=zi)

        return [float(x) for x in filtered.tolist()]

    async def get_window_result(self) -> WindowResult:
        async with self._lock:
            if not self.is_ready():
                raise RuntimeError(
                    f"Buffer not ready: have {len(self._buf)} / {self._capacity} samples"
                )
            raw = np.asarray(self._buf, dtype=np.float64)

        filtered = bandpass_filter(raw, fs=FS, sos=self._sos)
        window = filtered[TRANSIENT_SAMPLES:]
        raw_window = raw[TRANSIENT_SAMPLES:]
        if window.shape[0] != WINDOW_SAMPLES:
            raise RuntimeError(
                f"Expected trailing window of {WINDOW_SAMPLES}, got {window.shape[0]}"
            )
        if raw_window.shape[0] != WINDOW_SAMPLES:
            raise RuntimeError(
                f"Expected raw trailing window of {WINDOW_SAMPLES}, "
                f"got {raw_window.shape[0]}"
            )

        sqi = resolve_sqi(
            raw_window=raw_window,
            filtered_window=window,
            mode=self._sqi_mode,
            ksqi_threshold=self._ksqi_threshold,
        )
        normalized = zscore_normalize(window).astype(np.float32)
        metrics = compute_cardio_metrics(normalized)
        if self._sos_model is not None:
            model_filtered = bandpass_filter(raw, fs=FS, sos=self._sos_model)
            model_window = model_filtered[TRANSIENT_SAMPLES:]
            model_normalized = zscore_normalize(model_window).astype(np.float32)
            tensor = model_normalized.reshape(1, 1, WINDOW_SAMPLES)
        else:
            tensor = normalized.reshape(1, 1, WINDOW_SAMPLES)
        return WindowResult(
            tensor=tensor,
            filtered_window=window,
            normalized_window=normalized.astype(np.float64),
            sqi=sqi,
            metrics=metrics,
            unreliable=sqi < SQI_THRESHOLD,
        )
