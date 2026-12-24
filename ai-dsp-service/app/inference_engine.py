from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import onnxruntime as ort

CLASS_NAMES: Final[tuple[str, ...]] = ("Normal", "AFib", "Noise")
CONTRACT_KEYS: Final[tuple[str, ...]] = ("NORMAL", "ARRHYTHMIA", "NOISE")
NUM_CLASSES: Final[int] = 3
NORMAL_CLASS: Final[int] = 0
PATHOLOGY_CLASS: Final[int] = 1
NOISE_CLASS: Final[int] = 2

# Пороги FINAL_CONFIG (split_v2, pooled OOF seed 42). Якщо ONNX має
# metadata_props tau_arrhythmia / tau_noise, використовуються вони.
TAU_AFIB: Final[float] = 0.10
NOISE_OVERRIDE_THRESHOLD: Final[float] = 0.70
DEFAULT_F_HIGH: Final[float] = 8.0
META_TAU_ARRHYTHMIA: Final[str] = "tau_arrhythmia"
META_TAU_NOISE: Final[str] = "tau_noise"
META_F_HIGH: Final[str] = "f_high"
WINDOW_SHAPE: Final[tuple[int, int, int]] = (1, 1, 1000)
ATTENTION_TIME_STEPS: Final[int] = 125

DEFAULT_MODEL_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx"
)


@dataclass(frozen=True)
class InferenceResult:
    class_id: int
    class_name: str
    probabilities: dict[str, float]
    latency_ms: float
    attention_weights: list[float] | None = None


def _threshold_from_metadata(meta: dict[str, str], key: str, default: float) -> float:
    raw = meta.get(key)
    if raw is None:
        return default
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"ONNX metadata {key}={raw!r} is outside [0, 1]")
    return value


def _f_high_from_metadata(
    meta: dict[str, str],
    key: str = META_F_HIGH,
    default: float = DEFAULT_F_HIGH,
) -> float:
    raw = meta.get(key)
    if raw is None:
        return default
    value = float(raw)
    if not 0.5 < value < 50.0:
        raise ValueError(f"ONNX metadata {key}={raw!r} must be in (0.5, 50.0) Hz")
    return value


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def apply_decision_thresholds(
    probs: np.ndarray,
    *,
    tau: float = TAU_AFIB,
    noise_threshold: float = NOISE_OVERRIDE_THRESHOLD,
) -> int:
    if probs.shape != (NUM_CLASSES,):
        raise ValueError(f"Expected probs shape ({NUM_CLASSES},), got {probs.shape}")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities contain NaN or Inf")

    if float(probs[NOISE_CLASS]) >= noise_threshold:
        return NOISE_CLASS
    if float(probs[PATHOLOGY_CLASS]) >= tau:
        return PATHOLOGY_CLASS
    return NORMAL_CLASS


class CardioInferenceEngine:
    def __init__(self, model_path: str | Path | None = None) -> None:
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not path.is_file():
            alt = path.with_name("cardio_model.onnx")
            if alt.is_file():
                path = alt
            else:
                raise FileNotFoundError(f"ONNX model not found: {path}")

        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self._session = ort.InferenceSession(
            str(path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError("ONNX model has no inputs or outputs")
        self._input_name: str = inputs[0].name
        self._output_names: list[str] = [o.name for o in outputs]
        self._logits_name: str = self._output_names[0]
        self._attention_name: str | None = None
        for name in self._output_names[1:]:
            if "attention" in name.lower():
                self._attention_name = name
                break
        if self._attention_name is None and len(self._output_names) >= 2:
            self._attention_name = self._output_names[1]
        meta = dict(self._session.get_modelmeta().custom_metadata_map)
        self.tau_arrhythmia: float = _threshold_from_metadata(
            meta, META_TAU_ARRHYTHMIA, TAU_AFIB
        )
        self.tau_noise: float = _threshold_from_metadata(
            meta, META_TAU_NOISE, NOISE_OVERRIDE_THRESHOLD
        )
        self.f_high: float = _f_high_from_metadata(
            meta, META_F_HIGH, DEFAULT_F_HIGH
        )
        self.model_name: str = path.name
        self.model_path: Path = path
        self.model_sha256: str = hashlib.sha256(path.read_bytes()).hexdigest()
        self.metadata: dict[str, str] = meta

    @property
    def has_attention(self) -> bool:
        return self._attention_name is not None

    def describe(self) -> dict[str, object]:
        return {
            "name": self.model_name,
            "sha256": self.model_sha256,
            "tau_arrhythmia": self.tau_arrhythmia,
            "tau_noise": self.tau_noise,
            "f_high": self.f_high,
            "attention": self.has_attention,
            "checkpoint_sha256": self.metadata.get("checkpoint_sha256"),
            "split": self.metadata.get("split"),
        }

    def predict(self, window: np.ndarray) -> InferenceResult:
        arr = np.asarray(window, dtype=np.float32)
        if arr.shape != WINDOW_SHAPE:
            raise ValueError(f"Expected window shape {WINDOW_SHAPE}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("window contains NaN or Inf values")

        t0 = time.perf_counter()
        run_names = [self._logits_name]
        if self._attention_name is not None:
            run_names.append(self._attention_name)
        outputs = self._session.run(
            run_names,
            {self._input_name: arr},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim != 2 or logits.shape[-1] != NUM_CLASSES:
            raise RuntimeError(f"Unexpected logits shape: {logits.shape}")

        attention_weights: list[float] | None = None
        if len(outputs) >= 2:
            attn = np.asarray(outputs[1], dtype=np.float64)
            if attn.ndim == 2:
                attn = attn[0]
            if attn.ndim != 1:
                raise RuntimeError(f"Unexpected attention shape: {attn.shape}")
            if not np.isfinite(attn).all():
                raise RuntimeError("attention weights contain NaN or Inf")
            attention_weights = [float(x) for x in attn.tolist()]

        probs = _softmax(logits)[0]
        class_id = apply_decision_thresholds(
            probs, tau=self.tau_arrhythmia, noise_threshold=self.tau_noise
        )
        prob_dict = {
            CONTRACT_KEYS[i]: float(probs[i]) for i in range(NUM_CLASSES)
        }
        return InferenceResult(
            class_id=class_id,
            class_name=CLASS_NAMES[class_id],
            probabilities=prob_dict,
            latency_ms=float(latency_ms),
            attention_weights=attention_weights,
        )
