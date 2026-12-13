

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator
from uuid import UUID

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.generator import _normalize_mitbih_amplitude, try_load_dataset_records
from app.inference_engine import CardioInferenceEngine
from app.influx_writer import InfluxWriter
from app.kafka_io import KafkaBridge
from app.llm_assistant import LlmSoapAssistant
from app.schemas import (
    ControlMessage,
    ControlRequestBody,
    GeneratorParams,
    RawIngestPacket,
    SoapRequestBody,
    SoapResponseBody,
)
from app.session_manager import SessionCapacityError, SessionManager
from app.telemetry_ws_auth import verify_telemetry_ws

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
    engine_lock = asyncio.Lock()
    dataset_records = try_load_dataset_records(settings.data_raw_dir)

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

    sqi_mode = settings.sqi_mode
    if sqi_mode not in {"post_filter", "pre_filter_ksqi"}:
        logger.warning("Unknown SQI_MODE=%r; falling back to post_filter", sqi_mode)
        sqi_mode = "post_filter"
    sessions = SessionManager(
        engine=engine,
        engine_lock=engine_lock,
        kafka=kafka,
        influx=influx,
        dataset_records=dataset_records,
        chunk_size=settings.chunk_size,
        chunk_interval_ms=settings.chunk_interval_ms,
        max_sessions=settings.max_sessions,
        sqi_mode=sqi_mode,  # type: ignore[arg-type]
        ksqi_threshold=settings.ksqi_threshold,
    )
    await sessions.start_control_loop()

    if settings.auto_start_generator:
        await sessions.ensure_session(
            settings.default_telemetry_token,
            feed_mode="internal",
        )

    llm = LlmSoapAssistant(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_s=settings.llm_timeout_s,
        enabled=settings.llm_enabled,
    )

    app.state.engine = engine
    app.state.sessions = sessions
    app.state.kafka = kafka
    app.state.influx = influx
    app.state.llm = llm

    logger.info(
        "Service ready model=%s kafka=%s influx=%s llm=%s max_sessions=%s "
        "auto_token=%s",
        engine.describe(),
        kafka is not None,
        influx is not None,
        settings.ollama_model if settings.llm_enabled else "disabled",
        settings.max_sessions,
        settings.default_telemetry_token,
    )
    yield

    await sessions.stop_all()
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
    sessions: SessionManager = app.state.sessions
    engine: CardioInferenceEngine = app.state.engine
    influx: InfluxWriter | None = app.state.influx
    kafka: KafkaBridge | None = app.state.kafka
    agg = sessions.aggregate_health()
    return JSONResponse(
        {
            "status": "ok",
            "service": "ai-dsp-service",
            "model": engine.model_name,
            "model_info": engine.describe(),
            "default_telemetry_token": str(settings.default_telemetry_token),
            "active_count": agg["active_count"],
            "max_sessions": agg["max_sessions"],
            "packets_published": agg["packets_published"],
            "sessions": agg["sessions"],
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
    
    sessions: SessionManager = app.state.sessions
    return JSONResponse(
        {
            "active_count": sessions.session_count,
            "max_sessions": sessions.max_sessions,
            "sessions": sessions.list_status(),
        }
    )

@app.post("/control/{telemetry_token}")
async def post_control(
    telemetry_token: UUID,
    body: ControlRequestBody,
) -> dict[str, Any]:
    
    sessions: SessionManager = app.state.sessions
    kafka: KafkaBridge | None = app.state.kafka

    msg = ControlMessage(
        telemetry_token=telemetry_token,
        command=body.command,
        mode=body.mode,
        params=body.params or GeneratorParams(),
    )
    payload = msg.model_dump(mode="json")

    if kafka is not None:
        await kafka.publish_control(payload, key=str(telemetry_token))

    if msg.command == "STOP_GENERATOR":
        pipeline = sessions.get(telemetry_token)
        if pipeline is None:
            return {
                "accepted": True,
                "published_to_kafka": kafka is not None,
                "control": payload,
                "generator": None,
                "note": "no active session",
            }
        status_snapshot = await pipeline.apply_control(msg)
        return {
            "accepted": True,
            "published_to_kafka": kafka is not None,
            "control": payload,
            "generator": status_snapshot,
        }

    try:
        pipeline = await sessions.ensure_session(
            telemetry_token,
            feed_mode="internal",
        )
    except SessionCapacityError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    status_snapshot = await pipeline.apply_control(msg)
    return {
        "accepted": True,
        "published_to_kafka": kafka is not None,
        "control": payload,
        "generator": status_snapshot,
    }

@app.websocket("/ws/telemetry/{telemetry_token}")
async def ws_telemetry_ingest(
    websocket: WebSocket,
    telemetry_token: UUID,
) -> None:
    settings: Settings = app.state.settings if hasattr(app.state, "settings") else get_settings()
    ok, reason = verify_telemetry_ws(
        telemetry_token,
        websocket.query_params.get("exp"),
        websocket.query_params.get("sig"),
        settings.telemetry_ws_secret,
    )
    if not ok:
        # Accept then close with policy violation so clients get a WS close code.
        await websocket.accept()
        await websocket.close(code=1008, reason=f"unauthorized:{reason}")
        return

    sessions: SessionManager = app.state.sessions
    await websocket.accept()

    try:
        pipeline = await sessions.ensure_session(
            telemetry_token,
            feed_mode="external",
        )
    except SessionCapacityError:
        await websocket.close(code=1013, reason="session capacity exceeded")
        return

    logger.info("WS ingest connected token=%s", telemetry_token)
    try:
        while True:
            if pipeline.feed_mode != "external":
                await websocket.close(
                    code=1001,
                    reason="switched to internal generator",
                )
                break
            try:
                raw_text = await websocket.receive_text()
            except WebSocketDisconnect:
                logger.info("WS ingest disconnected token=%s", telemetry_token)
                break

            try:
                packet = RawIngestPacket.model_validate_json(raw_text)
            except ValidationError:
                await websocket.close(code=1003, reason="invalid ingest payload")
                break

            normalized = _normalize_mitbih_amplitude(np.asarray(packet.samples))
            timestamp_ms = int(float(packet.timestamp) * 1000.0)
            try:
                await pipeline.ingest_raw_chunk(
                    [float(x) for x in normalized.tolist()],
                    ground_truth_label=packet.ground_truth_label,
                    timestamp_ms=timestamp_ms,
                )
            except RuntimeError:
                await websocket.close(
                    code=1001,
                    reason="switched to internal generator",
                )
                break
    except WebSocketDisconnect:
        logger.info("WS ingest closed token=%s", telemetry_token)

@app.post("/llm/soap", response_model=SoapResponseBody)
async def post_llm_soap(body: SoapRequestBody) -> SoapResponseBody:
    
    llm: LlmSoapAssistant = app.state.llm
    metrics = dict(body.session_metrics or {})
    
    for banned in ("full_name", "patient_name", "email", "medical_history", "pii"):
        metrics.pop(banned, None)
    result = await llm.generate_soap(metrics)
    return SoapResponseBody(
        soap_summary_text=result["soap_summary_text"],
        source=result["source"],
    )
