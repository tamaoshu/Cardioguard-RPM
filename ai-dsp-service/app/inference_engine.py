

from __future__ import annotations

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

TAU_AFIB: Final[float] = 0.20 
NOISE_OVERRIDE_THRESHOLD: Final[float] = 0.50 
WINDOW_SHAPE: Final[tuple[int, int, int]] = (1, 1, 1000) 

DEFAULT_MODEL_PATH: Final[Path] = (
    Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx"
)

@dataclass(frozen=True)
class InferenceResult:
    

    class_id: int
    class_name: str
    probabilities: dict[str, float]
    latency_ms: float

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
        self._output_name: str = outputs[0].name
        self.model_name: str = path.name
        self.model_path: Path = path

    def predict(self, window: np.ndarray) -> InferenceResult:
        
        arr = np.asarray(window, dtype=np.float32)
        if arr.shape != WINDOW_SHAPE:
            raise ValueError(f"Expected window shape {WINDOW_SHAPE}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("window contains NaN or Inf values")

        t0 = time.perf_counter()
        outputs = self._session.run(
            [self._output_name],
            {self._input_name: arr},
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.ndim != 2 or logits.shape[-1] != NUM_CLASSES:
            raise RuntimeError(f"Unexpected logits shape: {logits.shape}")

        probs = _softmax(logits)[0]
        class_id = apply_decision_thresholds(probs)
        prob_dict = {
            CONTRACT_KEYS[i]: float(probs[i]) for i in range(NUM_CLASSES)
        }
        return InferenceResult(
            class_id=class_id,
            class_name=CLASS_NAMES[class_id],
            probabilities=prob_dict,
            latency_ms=float(latency_ms),
        )
