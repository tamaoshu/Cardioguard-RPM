

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE: Final[int] = 100
DEFAULT_BPM: Final[float] = 75.0
DEFAULT_NOISE_LEVEL: Final[float] = 0.02
NOISE_LABEL_THRESHOLD: Final[float] = 0.35
MOTION_SPIKE_PROB: Final[float] = 0.002
MOTION_SPIKE_AMP: Final[float] = 3.5
DRIFT_FREQ_HZ: Final[float] = 0.25  
DRIFT_AMP: Final[float] = 0.15

RhythmType = Literal["normal", "afib", "bradycardia", "tachycardia"]
GroundTruthLabel = Literal["normal", "afib", "noise"]
SourceMode = Literal["dataset", "synthetic"]

VALID_RHYTHMS: Final[frozenset[str]] = frozenset(
    {"normal", "afib", "bradycardia", "tachycardia"}
)

BEAT_GAUSSIANS: Final[tuple[tuple[float, float, float], ...]] = (
    (1.20, 0.000, 0.018),
    (-0.25, 0.035, 0.022),
    (0.35, 0.180, 0.050),
)

PROFILE_GROUND_TRUTH: Final[dict[str, GroundTruthLabel]] = {
    "normal": "normal",
    "arrhythmia": "afib",
    "noise": "noise",
}

PROFILE_RECORDS: Final[dict[str, int]] = {
    "normal": 100,
    "arrhythmia": 232,  # test-side AF (split_v2); was 201 (train/DS1)
    "noise": 105,
}

SYNTHETIC_RECORD_ID: Final[int] = 0
FS_ORIG: Final[int] = 360
RESAMPLE_UP: Final[int] = 5
RESAMPLE_DOWN: Final[int] = 18

MITBIH_TARGET_PEAK: Final[float] = 1.5

def _normalize_mitbih_amplitude(signal: np.ndarray) -> np.ndarray:
    
    arr = np.asarray(signal, dtype=np.float64)
    demeaned = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(demeaned))) if demeaned.size else 0.0
    if peak < 1e-9:
        return demeaned
    return demeaned * (MITBIH_TARGET_PEAK / peak)

@dataclass(frozen=True)
class SignalBatch:
    

    samples: np.ndarray
    ground_truth_label: str
    record_id: int

@dataclass
class SyntheticParams:
    

    bpm: float = DEFAULT_BPM
    rhythm_type: RhythmType = "normal"
    noise_level: float = DEFAULT_NOISE_LEVEL
    baseline_drift: bool = False

    def clamped(self) -> SyntheticParams:
        
        rhythm = self.rhythm_type if self.rhythm_type in VALID_RHYTHMS else "normal"
        bpm = float(np.clip(self.bpm, 40.0, 180.0))
        if rhythm == "bradycardia":
            bpm = min(bpm, 49.0) if bpm < 50.0 else 45.0
        elif rhythm == "tachycardia":
            bpm = max(bpm, 101.0) if bpm > 100.0 else 120.0
        elif rhythm == "normal":
            bpm = float(np.clip(bpm, 60.0, 90.0))
        noise = float(np.clip(self.noise_level, 0.0, 0.5))
        return SyntheticParams(
            bpm=bpm,
            rhythm_type=rhythm,  # type: ignore[arg-type]
            noise_level=noise,
            baseline_drift=bool(self.baseline_drift),
        )

    def as_dict(self) -> dict[str, Any]:
        
        c = self.clamped()
        return {
            "bpm": float(c.bpm),
            "rhythm_type": str(c.rhythm_type),
            "noise_level": float(c.noise_level),
            "baseline_drift": bool(c.baseline_drift),
        }

class BaseSignalSource(ABC):
    

    @abstractmethod
    async def next_batch(self, n: int) -> SignalBatch:
        pass
        

    @abstractmethod
    async def update_params(self, **kwargs: Any) -> None:
        pass
        

    @abstractmethod
    def status(self) -> dict[str, Any]:
        pass
        

def _gaussian_sum(
    t_rel: np.ndarray,
    components: tuple[tuple[float, float, float], ...] = BEAT_GAUSSIANS,
) -> np.ndarray:
    
    y = np.zeros_like(t_rel, dtype=np.float64)
    for amp, mu, sigma in components:
        sig = max(float(sigma), 1e-6)
        y += float(amp) * np.exp(-0.5 * ((t_rel - float(mu)) / sig) ** 2)
    return y

def resolve_ground_truth(
    rhythm_type: str,
    noise_level: float,
    *,
    force_noise: bool = False,
) -> GroundTruthLabel:
    
    if force_noise or float(noise_level) >= NOISE_LABEL_THRESHOLD:
        return "noise"
    if rhythm_type == "afib":
        return "afib"
    return "normal"

def _load_mitbih_csv(record_id: int, raw_dir: Path) -> np.ndarray:
    
    path = raw_dir / f"{record_id}.csv"
    if not path.is_file():
        
        path = raw_dir / f"{record_id:03d}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"MIT-BIH CSV not found for record {record_id}: {path}")

    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    names = [str(n).lower() for n in data.dtype.names or ()]
    col = None
    for candidate in ("mlii", "v5", "'mlii'", "mlII".lower()):
        if candidate in names:
            col = data.dtype.names[names.index(candidate)]
            break
    if col is None:
        
        if len(names) < 2:
            raise ValueError(f"Cannot locate MLII column in {path}")
        col = data.dtype.names[1]

    signal = np.asarray(data[col], dtype=np.float64)
    if signal.size < FS_ORIG:
        raise ValueError(f"Record {record_id} too short: {signal.size} samples")
    resampled = resample_poly(signal, RESAMPLE_UP, RESAMPLE_DOWN)
    return _normalize_mitbih_amplitude(np.asarray(resampled, dtype=np.float64))

def try_load_dataset_records(raw_dir: Path | None) -> dict[str, np.ndarray] | None:
    
    if raw_dir is None or not raw_dir.is_dir():
        return None
    records: dict[str, np.ndarray] = {}
    try:
        for profile, rec_id in PROFILE_RECORDS.items():
            records[profile] = _load_mitbih_csv(rec_id, raw_dir)
        logger.info("Loaded dataset profiles from %s: %s", raw_dir, sorted(records))
        return records
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.warning("Dataset replay unavailable (%s); synthetic-only mode", exc)
        return None

class SyntheticSignalEngine(BaseSignalSource):
    

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        params: SyntheticParams | None = None,
        *,
        seed: int | None = 42,
    ) -> None:
        if sample_rate < 1:
            raise ValueError(f"sample_rate must be >= 1, got {sample_rate}")
        self.sample_rate: int = int(sample_rate)
        self._lock = asyncio.Lock()
        self._params = (params or SyntheticParams()).clamped()
        self._rng = np.random.default_rng(seed)
        self._sample_clock: int = 0
        self._next_peak_sample: float = float(self.sample_rate) * 0.3
        self._amp_scale: float = 1.0
        self._rr_history: list[float] = []
        self._recent_peaks: list[float] = []

    @property
    def params(self) -> SyntheticParams:
        
        return self._params

    def status(self) -> dict[str, Any]:
        
        p = self._params
        return {
            "mode": "synthetic",
            "sample_rate": int(self.sample_rate),
            "synthetic_params": p.as_dict(),
            "ground_truth_label": resolve_ground_truth(p.rhythm_type, p.noise_level),
            "sample_clock": int(self._sample_clock),
        }

    async def update_params(self, **kwargs: Any) -> None:
        
        async with self._lock:
            current = self._params
            bpm = kwargs.get("bpm", current.bpm)
            rhythm = kwargs.get("rhythm_type", current.rhythm_type)
            noise = kwargs.get("noise_level", current.noise_level)
            drift = kwargs.get("baseline_drift", current.baseline_drift)
            if not isinstance(rhythm, str) or rhythm not in VALID_RHYTHMS:
                raise ValueError(
                    f"rhythm_type must be one of {sorted(VALID_RHYTHMS)}, got {rhythm!r}"
                )
            try:
                bpm_f = float(bpm)
                noise_f = float(noise)
            except (TypeError, ValueError) as exc:
                raise ValueError("bpm and noise_level must be numeric") from exc
            self._params = SyntheticParams(
                bpm=bpm_f,
                rhythm_type=rhythm,  # type: ignore[arg-type]
                noise_level=noise_f,
                baseline_drift=bool(drift),
            ).clamped()

    def _rr_seconds(self, params: SyntheticParams) -> float:
        
        mean_rr = 60.0 / max(float(params.bpm), 1.0)
        if params.rhythm_type == "afib":
            sigma_frac = 0.25
            self._amp_scale = float(self._rng.uniform(0.7, 1.3))
        else:
            sigma_frac = 0.03
            self._amp_scale = 1.0
        rr = float(self._rng.normal(mean_rr, mean_rr * sigma_frac))
        rr = float(np.clip(rr, 60.0 / 220.0, 60.0 / 30.0))
        self._rr_history.append(rr)
        if len(self._rr_history) > 500:
            self._rr_history = self._rr_history[-500:]
        return rr

    def _advance_peak_scheduler(self, end_sample: float, params: SyntheticParams) -> None:
        
        margin = 0.5 * float(self.sample_rate)
        while self._next_peak_sample <= end_sample + margin:
            self._recent_peaks.append(self._next_peak_sample)
            rr_s = self._rr_seconds(params)
            self._next_peak_sample += rr_s * float(self.sample_rate)
        cutoff = self._sample_clock - margin
        self._recent_peaks = [p for p in self._recent_peaks if p >= cutoff]

    def generate_batch(self, n: int) -> SignalBatch:
        
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        params = self._params
        fs = float(self.sample_rate)
        t0 = self._sample_clock / fs
        indices = np.arange(n, dtype=np.float64)
        abs_samples = self._sample_clock + indices
        t = t0 + indices / fs

        margin = 0.4 * fs
        self._advance_peak_scheduler(float(abs_samples[-1]), params)
        relevant = [
            p
            for p in self._recent_peaks
            if (self._sample_clock - margin) <= p <= (abs_samples[-1] + margin)
        ]

        signal = np.zeros(n, dtype=np.float64)
        for peak_s in relevant:
            t_rel = (abs_samples - peak_s) / fs
            amp = float(self._rng.uniform(0.7, 1.3)) if params.rhythm_type == "afib" else 1.0
            signal += amp * _gaussian_sum(t_rel)

        signal += 0.04 * np.sin(2.0 * np.pi * 1.2 * t)
        if params.baseline_drift:
            signal += DRIFT_AMP * np.sin(2.0 * np.pi * DRIFT_FREQ_HZ * t)

        noise_level = float(params.noise_level)
        if noise_level > 0.0:
            signal += self._rng.normal(0.0, noise_level, size=n)
            spike_mask = self._rng.random(n) < MOTION_SPIKE_PROB * (1.0 + 4.0 * noise_level)
            n_spikes = int(np.sum(spike_mask))
            if n_spikes > 0:
                signal[spike_mask] += self._rng.choice(
                    [-MOTION_SPIKE_AMP, MOTION_SPIKE_AMP], size=n_spikes
                )

        if not np.all(np.isfinite(signal)):
            signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)

        label = resolve_ground_truth(params.rhythm_type, noise_level)
        self._sample_clock += n
        return SignalBatch(
            samples=signal,
            ground_truth_label=label,
            record_id=SYNTHETIC_RECORD_ID,
        )

    async def next_batch(self, n: int) -> SignalBatch:
        
        async with self._lock:
            return self.generate_batch(n)

@dataclass
class DatasetReplaySource(BaseSignalSource):
    

    records: dict[str, np.ndarray]
    profile_record_ids: dict[str, int]
    initial_profile: str = "normal"
    sample_rate: int = DEFAULT_SAMPLE_RATE
    seed: int = 42
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    current_profile: str = field(init=False)
    noise_level: float = 0.0
    cursors: dict[str, int] = field(init=False)
    last_emitted_sample: float | None = None
    _pending_continuity: bool = False
    _active_stream_profile: str = field(init=False)
    _sample_clock: int = 0
    _noise_scales: dict[str, float] = field(init=False)
    _drift_amps: dict[str, float] = field(init=False)
    _rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.initial_profile not in self.records:
            raise ValueError(f"Unknown initial profile {self.initial_profile!r}")
        self.current_profile = self.initial_profile
        self._active_stream_profile = self.initial_profile
        self.cursors = {name: 0 for name in self.records}
        
        self._noise_scales = {
            name: float(max(0.05, 0.05 * float(np.std(sig))))
            for name, sig in self.records.items()
        }
        self._drift_amps = {
            name: float(max(0.02, 0.02 * float(np.std(sig))))
            for name, sig in self.records.items()
        }
        self._rng = np.random.default_rng(self.seed)

    async def seed_continuity(self, last_sample: float | None) -> None:
        
        async with self._lock:
            self.last_emitted_sample = (
                float(last_sample) if last_sample is not None else None
            )
            self._pending_continuity = last_sample is not None

    def status(self) -> dict[str, Any]:
        
        return {
            "mode": "dataset",
            "current_profile": self.current_profile,
            "noise_injection_level": float(self.noise_level),
            "ground_truth_label": PROFILE_GROUND_TRUTH.get(
                self.current_profile, "normal"
            ),
            "sample_clock": int(self._sample_clock),
        }

    async def update_params(self, **kwargs: Any) -> None:
        
        async with self._lock:
            if "profile" in kwargs and kwargs["profile"] is not None:
                profile = kwargs["profile"]
                if not isinstance(profile, str) or profile not in self.records:
                    raise ValueError(
                        f"Unknown profile {profile!r}. Expected one of "
                        f"{sorted(self.records)}"
                    )
                if profile != self._active_stream_profile:
                    self._pending_continuity = True
                self.current_profile = profile
                self._active_stream_profile = profile
            if "noise_level" in kwargs:
                try:
                    level = float(kwargs["noise_level"])
                except (TypeError, ValueError) as exc:
                    raise ValueError("noise_level must be numeric") from exc
                self.noise_level = float(np.clip(level, 0.0, 1.0))

    def _pull_raw(self, profile: str, n: int) -> np.ndarray:
        
        signal = self.records[profile]
        length = int(signal.size)
        cursor = int(self.cursors[profile]) % length
        end = cursor + n
        if end <= length:
            batch = signal[cursor:end].copy()
            cursor = end % length
        else:
            first = signal[cursor:]
            need = n - int(first.size)
            second = signal[:need]
            batch = np.concatenate([first, second])
            cursor = need
        self.cursors[profile] = cursor
        return batch

    def _apply_noise(self, profile: str, samples: np.ndarray) -> np.ndarray:
        
        level = float(self.noise_level)
        if level <= 0.0:
            return samples
        sigma = self._noise_scales[profile]
        amp = self._drift_amps[profile]
        noise = self._rng.normal(0.0, sigma * level, size=samples.shape)
        t0 = self._sample_clock / float(self.sample_rate)
        t = t0 + np.arange(samples.size, dtype=np.float64) / float(self.sample_rate)
        drift = level * amp * np.sin(2.0 * np.pi * 0.3 * t)
        return samples + noise + drift

    async def next_batch(self, n: int) -> SignalBatch:
        
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        async with self._lock:
            profile = self.current_profile
            samples = self._pull_raw(profile, n)

            if self._pending_continuity and self.last_emitted_sample is not None:
                offset = float(self.last_emitted_sample) - float(samples[0])
                samples = samples + offset
                self._pending_continuity = False
            elif self._pending_continuity:
                self._pending_continuity = False

            samples = self._apply_noise(profile, samples)
            self.last_emitted_sample = float(samples[-1])
            self._sample_clock += int(samples.size)
            record_id = int(self.profile_record_ids.get(profile, 0))
            label = PROFILE_GROUND_TRUTH.get(profile, "normal")
            return SignalBatch(
                samples=samples,
                ground_truth_label=label,
                record_id=record_id,
            )

class SessionGenerator:
    

    def __init__(
        self,
        raw_dir: Path | None = None,
        *,
        records: dict[str, np.ndarray] | None = None,
        seed: int | None = 42,
    ) -> None:
        self._lock = asyncio.Lock()
        self._mode: SourceMode = "synthetic"
        self._running: bool = False
        self._last_emitted_sample: float | None = None
        self._synthetic = SyntheticSignalEngine(seed=seed)
        loaded = records if records is not None else try_load_dataset_records(raw_dir)
        self._dataset: DatasetReplaySource | None = None
        if loaded is not None:
            self._dataset = DatasetReplaySource(
                records=loaded,
                profile_record_ids=dict(PROFILE_RECORDS),
                seed=int(seed) if seed is not None else 42,
            )
        self._dataset_available = self._dataset is not None

    @property
    def mode(self) -> SourceMode:
        
        return self._mode

    @property
    def running(self) -> bool:
        
        return self._running

    def status(self) -> dict[str, Any]:
        
        active = self._active_source()
        payload = active.status() if active is not None else {}
        payload.update(
            {
                "running": self._running,
                "requested_mode": self._mode,
                "dataset_available": self._dataset_available,
            }
        )
        return payload

    def _active_source(self) -> BaseSignalSource:
        if self._mode == "dataset" and self._dataset is not None:
            return self._dataset
        return self._synthetic

    async def start(self) -> None:
        
        async with self._lock:
            self._running = True

    async def stop(self) -> None:
        
        async with self._lock:
            self._running = False

    async def set_mode(self, mode: SourceMode) -> None:
        
        bridge: float | None = None
        need_bridge = False
        async with self._lock:
            if mode == "dataset" and self._dataset is None:
                raise RuntimeError("Dataset replay is unavailable (missing MIT-BIH CSVs)")
            prev = self._mode
            if prev != mode and mode == "dataset" and self._dataset is not None:
                need_bridge = True
                bridge = self._last_emitted_sample
            self._mode = mode
        if need_bridge and self._dataset is not None:
            await self._dataset.seed_continuity(bridge)

    async def _apply_mode_and_params(
        self,
        *,
        mode: SourceMode | None,
        bpm: float | None,
        rhythm_type: str | None,
        noise_level: float | None,
        baseline_drift: bool | None,
        profile: str | None,
    ) -> None:
        
        if mode is not None:
            await self.set_mode(mode)

        source = self._active_source()
        if isinstance(source, SyntheticSignalEngine):
            kwargs: dict[str, Any] = {}
            if bpm is not None:
                kwargs["bpm"] = bpm
            if rhythm_type is not None:
                kwargs["rhythm_type"] = rhythm_type
            if noise_level is not None:
                kwargs["noise_level"] = noise_level
            if baseline_drift is not None:
                kwargs["baseline_drift"] = baseline_drift
            if kwargs:
                await source.update_params(**kwargs)
        elif isinstance(source, DatasetReplaySource):
            kwargs = {}
            if profile is not None:
                kwargs["profile"] = profile
            elif rhythm_type == "afib":
                kwargs["profile"] = "arrhythmia"
            elif rhythm_type == "normal":
                kwargs["profile"] = "normal"
            if noise_level is not None:
                kwargs["noise_level"] = noise_level
                if noise_level >= NOISE_LABEL_THRESHOLD:
                    kwargs["profile"] = "noise"
            if kwargs:
                await source.update_params(**kwargs)

    async def apply_control(
        self,
        *,
        command: str,
        mode: SourceMode | None = None,
        bpm: float | None = None,
        rhythm_type: str | None = None,
        noise_level: float | None = None,
        baseline_drift: bool | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        
        if command == "STOP_GENERATOR":
            await self.stop()
        elif command == "START_GENERATOR":
            await self.start()
            await self._apply_mode_and_params(
                mode=mode,
                bpm=bpm,
                rhythm_type=rhythm_type,
                noise_level=noise_level,
                baseline_drift=baseline_drift,
                profile=profile,
            )
        elif command in {"UPDATE_GENERATOR", "SWITCH_MODE"}:
            await self._apply_mode_and_params(
                mode=mode,
                bpm=bpm,
                rhythm_type=rhythm_type,
                noise_level=noise_level,
                baseline_drift=baseline_drift,
                profile=profile,
            )
            if command == "UPDATE_GENERATOR" and not self._running:
                await self.start()
        else:
            raise ValueError(f"Unknown command: {command}")

        return self.status()

    async def next_batch(self, n: int = 10) -> SignalBatch:
        
        if not self._running:
            raise RuntimeError("Generator is stopped")
        batch = await self._active_source().next_batch(n)
        if batch.samples.size > 0:
            self._last_emitted_sample = float(batch.samples[-1])
        return batch
