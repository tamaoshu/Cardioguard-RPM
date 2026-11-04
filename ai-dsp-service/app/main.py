
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.dsp_pipeline import ECGRingBuffer
from app.generator import SessionGenerator
from app.inference_engine import CardioInferenceEngine
from app.influx_writer import InfluxWriter
from app.kafka_io import KafkaBridge
from app.llm_assistant import LlmSoapAssistant
from app.pipeline import TelemetryPipeline
from app.schemas import (
    ControlMessage,
    ControlRequestBody,
    GeneratorParams,
    SoapRequestBody,
    SoapResponseBody,
)

logger = logging.getLogger(__name__)

def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _configure_logging()
    settings = get_settings()
    app.state.settings = settings

    engine = CardioInferenceEngine(settings.model_path)
    buffer = ECGRingBuffer()
    generator = SessionGenerator(raw_dir=settings.data_raw_dir)

    kafka: KafkaBridge | None = None
    if settings.kafka_enabled:
        kafka = KafkaBridge(bootstrap_servers=settings.kafka_bootstrap_servers)
        try:
            await kafka.start()
        except Exception:
            logger.exception("Kafka unavailable; continuing without broker")
            kafka = None

    influx: InfluxWriter | None = None
    if settings.influx_enabled:
        influx = InfluxWriter(
            url=settings.influxdb_url,
            token=settings.influxdb_token,
            org=settings.influxdb_org,
            bucket=settings.influxdb_bucket,
        )
        try:
            await influx.start()
        except Exception:
            logger.exception("InfluxDB unavailable; continuing without TSDB")
            influx = None

    pipeline = TelemetryPipeline(
        telemetry_token=settings.default_telemetry_token,
        generator=generator,
        buffer=buffer,
        engine=engine,
        kafka=kafka,
        influx=influx,
        chunk_size=settings.chunk_size,
        chunk_interval_ms=settings.chunk_interval_ms,
    )
    if settings.auto_start_generator:
        await pipeline.start()

    llm = LlmSoapAssistant(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_s=settings.llm_timeout_s,
        enabled=settings.llm_enabled,
    )

    app.state.engine = engine
    app.state.pipeline = pipeline
    app.state.kafka = kafka
    app.state.influx = influx
    app.state.llm = llm

    logger.info(
        "Service ready model=%s kafka=%s influx=%s llm=%s token=%s",
        engine.model_name,
        kafka is not None,
        influx is not None,
        settings.ollama_model if settings.llm_enabled else "disabled",
        settings.default_telemetry_token,
    )
    yield

    await pipeline.stop()
    if kafka is not None:
        await kafka.stop()
    if influx is not None:
        await influx.stop()

app = FastAPI(
    title="CardioGuard-RPM DSP Service",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
async def health() -> JSONResponse:
    settings: Settings = app.state.settings
    pipeline: TelemetryPipeline = app.state.pipeline
    engine: CardioInferenceEngine = app.state.engine
    influx: InfluxWriter | None = app.state.influx
    kafka: KafkaBridge | None = app.state.kafka
    return JSONResponse(
        {
            "status": "ok",
            "service": "ai-dsp-service",
            "model": engine.model_name,
            "telemetry_token": str(settings.default_telemetry_token),
            "generator": pipeline.generator.status(),
            "packets_published": pipeline.packets_published,
            "kafka_enabled": kafka is not None,
            "influx_enabled": influx is not None,
            "influx_points_written": 0 if influx is None else influx.points_written,
            "backpressure_dropped_frames_total": (
                0 if kafka is None else kafka.control_queue.dropped_frames_total
            ),
        }
    )

@app.get("/status")
async def status() -> JSONResponse:
    pipeline: TelemetryPipeline = app.state.pipeline
    return JSONResponse(
        {
            "generator": pipeline.generator.status(),
            "last_analysis": pipeline.last_analysis,
            "packets_published": pipeline.packets_published,
            "buffer_samples": pipeline.buffer.count,
        }
    )

@app.post("/control/{telemetry_token}")
async def post_control(
    telemetry_token: UUID,
    body: ControlRequestBody,
) -> dict[str, Any]:
    settings: Settings = app.state.settings
    pipeline: TelemetryPipeline = app.state.pipeline
    kafka: KafkaBridge | None = app.state.kafka

    if telemetry_token != settings.default_telemetry_token:
        raise HTTPException(
            status_code=404,
            detail="Unknown telemetry_token for this service instance",
        )

    msg = ControlMessage(
        telemetry_token=telemetry_token,
        command=body.command,
        mode=body.mode,
        params=body.params or GeneratorParams(),
    )
    payload = msg.model_dump(mode="json")

    if kafka is not None:
        await kafka.publish_control(payload, key=str(telemetry_token))

    status_snapshot = await pipeline.apply_control(msg)
    return {
        "accepted": True,
        "published_to_kafka": kafka is not None,
        "control": payload,
        "generator": status_snapshot,
    }

@app.post("/llm/soap", response_model=SoapResponseBody)
async def post_llm_soap(body: SoapRequestBody) -> SoapResponseBody:
    llm: LlmSoapAssistant = app.state.llm
    metrics = dict(body.session_metrics or {})

    for banned in ("full_name", "patient_name", "email", "medical_history", "pii"):
        metrics.pop(banned, None)
    result = await llm.generate_soap(metrics)
    return SoapResponseBody(
        soap_summary_text=result["soap_summary_text"],
        source=result["source"],  # type: ignore[arg-type]
    )
