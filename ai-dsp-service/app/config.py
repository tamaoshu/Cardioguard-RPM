

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    kafka_bootstrap_servers: str = Field(
        default="localhost:19092",
        alias="KAFKA_BOOTSTRAP_SERVERS",
    )
    influxdb_url: str = Field(default="http://localhost:8086", alias="INFLUXDB_URL")
    influxdb_token: str = Field(
        default="cardioguard-influx-dev-token",
        alias="INFLUXDB_TOKEN",
    )
    influxdb_org: str = Field(default="zhytomyr_polytechnic", alias="INFLUXDB_ORG")
    influxdb_bucket: str = Field(default="biometrics_ts", alias="INFLUXDB_BUCKET")
    default_telemetry_token: UUID = Field(
        default=UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"),
        alias="DEFAULT_TELEMETRY_TOKEN",
    )
    model_path: Path = Field(
        default=Path(__file__).resolve().parents[1] / "models" / "cardio_cnn_lstm.onnx",
        alias="MODEL_PATH",
    )
    data_raw_dir: Path = Field(
        default=Path(__file__).resolve().parents[2] / "data" / "raw",
        alias="DATA_RAW_DIR",
    )
    auto_start_generator: bool = Field(default=True, alias="AUTO_START_GENERATOR")
    chunk_size: int = Field(default=10, alias="CHUNK_SIZE")
    chunk_interval_ms: int = Field(default=100, alias="CHUNK_INTERVAL_MS")
    max_sessions: int = Field(default=16, alias="MAX_SESSIONS", ge=1)
    kafka_enabled: bool = Field(default=True, alias="KAFKA_ENABLED")
    influx_enabled: bool = Field(default=True, alias="INFLUX_ENABLED")
    ollama_base_url: str = Field(
        default="http://ollama:11434",
        alias="OLLAMA_BASE_URL",
    )
    ollama_model: str = Field(default="qwen2.5:14b", alias="OLLAMA_MODEL")
    llm_timeout_s: float = Field(default=300.0, alias="LLM_TIMEOUT_S")
    llm_enabled: bool = Field(default=True, alias="LLM_ENABLED")
    # Legacy post-filter band-power SQI by default; optional pre_filter_ksqi (see analyze_sqi.py).
    sqi_mode: str = Field(default="post_filter", alias="SQI_MODE")
    ksqi_threshold: float = Field(
        default=1.9936138513636577,
        alias="KSQI_THRESHOLD",
    )
    telemetry_ws_secret: str = Field(
        default="cardioguard-telemetry-ws-dev-secret",
        alias="TELEMETRY_WS_SECRET",
    )
    telemetry_ws_ttl_sec: int = Field(default=3600, alias="TELEMETRY_WS_TTL_SEC", ge=1)

def get_settings() -> Settings:
    
    return Settings()
