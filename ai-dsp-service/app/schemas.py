

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

RhythmType = Literal["NORMAL", "AFIB", "TACHYCARDIA", "BRADYCARDIA"]
SourceMode = Literal["synthetic", "dataset"]
SignalSource = Literal["synthetic", "dataset", "edge"]
PredictedClass = Literal["NORMAL", "ARRHYTHMIA", "NOISE"]
ControlCommand = Literal[
    "UPDATE_GENERATOR",
    "START_GENERATOR",
    "STOP_GENERATOR",
    "SWITCH_MODE",
]

class GeneratorParams(BaseModel):
    

    bpm: float | None = Field(default=None, ge=40.0, le=180.0)
    rhythm_type: RhythmType | None = None
    noise_level: float | None = Field(default=None, ge=0.0, le=0.5)
    baseline_drift: bool | None = None
    profile: str | None = Field(
        default=None,
        description="Профіль replay: normal | arrhythmia | noise",
    )

class ControlMessage(BaseModel):
    

    telemetry_token: UUID
    command: ControlCommand = "UPDATE_GENERATOR"
    mode: SourceMode | None = None
    params: GeneratorParams = Field(default_factory=GeneratorParams)

class WaveformChunk(BaseModel):
    

    raw: list[float]
    filtered: list[float]

class AnalysisBlock(BaseModel):
    

    window_ready: bool
    hr_bpm: float = 0.0
    sdnn_ms: float = 0.0
    rmssd_ms: float = 0.0
    sqi: float = 0.0
    predicted_class: PredictedClass | Literal["UNRELIABLE_NOISE"] = "NORMAL"
    probabilities: dict[str, float] = Field(
        default_factory=lambda: {"NORMAL": 0.0, "ARRHYTHMIA": 0.0, "NOISE": 0.0}
    )
    ground_truth_class: PredictedClass | None = None
    is_match: bool | None = None
    inference_latency_ms: float = 0.0
    alert_blocked: bool = False
    attention_weights: list[float] | None = None

class ProcessedMessage(BaseModel):
    

    telemetry_token: UUID
    timestamp_ms: int
    waveform_chunk: WaveformChunk
    analysis: AnalysisBlock
    signal_source: SignalSource = "synthetic"

    def to_kafka_dict(self) -> dict[str, Any]:
        
        return self.model_dump(mode="json")

class RawIngestPacket(BaseModel):
    

    record_id: int = 0
    timestamp: float = Field(description="Unix time у секундах")
    sampling_rate: int = Field(default=100, ge=1)
    samples: list[float] = Field(
        min_length=1,
        description=(
            "Відліки ЕКГ у мілівольтах (мВ). Сервер не масштабує вхідні пакети; "
            "compute_sqi відкидає вікна з амплітудою >= 5.0 мВ після смугового фільтра."
        ),
    )
    ground_truth_label: str | None = None

    @field_validator("samples")
    @classmethod
    def _samples_finite(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("samples must be non-empty")
        for sample in value:
            if sample != sample:
                raise ValueError("samples contain NaN")
        return value

def map_rhythm_to_internal(rhythm: str) -> str:
    
    mapping = {
        "NORMAL": "normal",
        "AFIB": "afib",
        "TACHYCARDIA": "tachycardia",
        "BRADYCARDIA": "bradycardia",
        "normal": "normal",
        "afib": "afib",
        "tachycardia": "tachycardia",
        "bradycardia": "bradycardia",
    }
    key = mapping.get(rhythm)
    if key is None:
        raise ValueError(f"Unsupported rhythm_type: {rhythm!r}")
    return key

def map_gt_to_contract(label: str) -> PredictedClass:
    
    normalized = label.strip().lower()
    if normalized in {"afib", "arrhythmia"}:
        return "ARRHYTHMIA"
    if normalized == "noise":
        return "NOISE"
    return "NORMAL"

def map_pred_to_contract(class_name: str) -> PredictedClass:
    
    normalized = class_name.strip().lower()
    if normalized in {"afib", "arrhythmia"}:
        return "ARRHYTHMIA"
    if normalized == "noise":
        return "NOISE"
    return "NORMAL"

class ControlRequestBody(BaseModel):
    

    command: ControlCommand = "UPDATE_GENERATOR"
    mode: SourceMode | None = None
    params: GeneratorParams = Field(default_factory=GeneratorParams)

    @field_validator("params", mode="before")
    @classmethod
    def _default_params(cls, value: Any) -> Any:
        return value if value is not None else {}

class SoapRequestBody(BaseModel):
    

    session_metrics: dict[str, Any] = Field(default_factory=dict)

class SoapResponseBody(BaseModel):
    

    soap_summary_text: str
    source: Literal["ollama", "fallback"]
