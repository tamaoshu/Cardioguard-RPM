from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import UUID

import numpy as np

from app.dsp_pipeline import (
    ECGRingBuffer,
    KSQI_THRESHOLD_OOF,
    SQI_MODE_POST_FILTER,
    SqiMode,
)
from app.generator import PROFILE_RECORDS, SessionGenerator
from app.inference_engine import CardioInferenceEngine
from app.influx_writer import InfluxWriter
from app.kafka_io import KafkaBridge
from app.pipeline import FeedMode, TelemetryPipeline
from app.schemas import ControlMessage

logger = logging.getLogger(__name__)

class SessionCapacityError(RuntimeError):
    pass

class SessionManager:
    def __init__(
        self,
        *,
        engine: CardioInferenceEngine,
        engine_lock: asyncio.Lock,
        kafka: KafkaBridge | None,
        influx: InfluxWriter | None,
        dataset_records: dict[str, np.ndarray] | None,
        chunk_size: int,
        chunk_interval_ms: int,
        max_sessions: int = 16,
        sqi_mode: SqiMode = SQI_MODE_POST_FILTER,
        ksqi_threshold: float = KSQI_THRESHOLD_OOF,
    ) -> None:
        self.engine = engine
        self.engine_lock = engine_lock
        self.kafka = kafka
        self.influx = influx
        self.dataset_records = dataset_records
        self.chunk_size = chunk_size
        self.chunk_interval_ms = chunk_interval_ms
        self.max_sessions = max(1, int(max_sessions))
        self.sqi_mode: SqiMode = sqi_mode
        self.ksqi_threshold = float(ksqi_threshold)
        self._sessions: dict[UUID, TelemetryPipeline] = {}
        self._lock = asyncio.Lock()
        self._control_task: asyncio.Task[None] | None = None

    @property
    def session_count(self) -> int:
        
        return len(self._sessions)

    def get(self, token: UUID) -> TelemetryPipeline | None:
        
        return self._sessions.get(token)

    async def start_control_loop(self) -> None:
        
        if self.kafka is None:
            return
        if self._control_task is not None and not self._control_task.done():
            return
        self._control_task = asyncio.create_task(
            self.kafka.run_control_handler(self.dispatch_control),
            name="session-control-handler",
        )

    async def stop_control_loop(self) -> None:
        
        if self._control_task is None:
            return
        self._control_task.cancel()
        try:
            await self._control_task
        except asyncio.CancelledError:
            pass
        self._control_task = None

    def _build_pipeline(self, token: UUID, feed_mode: FeedMode) -> TelemetryPipeline:
        
        seed = (token.int ^ 0xC0FFEE) % (2**31 - 1)
        generator = SessionGenerator(
            records=self.dataset_records,
            seed=seed,
        )
        return TelemetryPipeline(
            telemetry_token=token,
            generator=generator,
            buffer=ECGRingBuffer(
                sqi_mode=self.sqi_mode,
                ksqi_threshold=self.ksqi_threshold,
                model_f_high=self.engine.f_high,
            ),
            engine=self.engine,
            kafka=self.kafka,
            influx=self.influx,
            chunk_size=self.chunk_size,
            chunk_interval_ms=self.chunk_interval_ms,
            engine_lock=self.engine_lock,
            feed_mode=feed_mode,
        )

    async def ensure_session(
        self,
        token: UUID,
        *,
        feed_mode: FeedMode,
    ) -> TelemetryPipeline:
        
        async with self._lock:
            existing = self._sessions.get(token)
            if existing is not None:
                await existing.set_feed_mode(feed_mode)
                if not existing.running:
                    await existing.start(feed_mode=feed_mode)
                return existing
            if len(self._sessions) >= self.max_sessions:
                raise SessionCapacityError(
                    f"MAX_SESSIONS={self.max_sessions} reached "
                    f"({len(self._sessions)} active)"
                )
            pipeline = self._build_pipeline(token, feed_mode)
            self._sessions[token] = pipeline
            await pipeline.start(feed_mode=feed_mode)
            logger.info(
                "Created session token=%s feed_mode=%s total=%d",
                token,
                feed_mode,
                len(self._sessions),
            )
            return pipeline

    async def stop_session(self, token: UUID) -> bool:
        
        async with self._lock:
            pipeline = self._sessions.pop(token, None)
        if pipeline is None:
            return False
        await pipeline.stop()
        return True

    async def stop_all(self) -> None:
        
        await self.stop_control_loop()
        async with self._lock:
            tokens = list(self._sessions.keys())
        for token in tokens:
            await self.stop_session(token)

    async def dispatch_control(self, payload: dict[str, Any]) -> None:
        
        try:
            msg = ControlMessage.model_validate(payload)
        except Exception:
            logger.exception("Invalid control payload")
            return

        if msg.command == "STOP_GENERATOR":
            pipeline = self.get(msg.telemetry_token)
            if pipeline is None:
                logger.debug(
                    "STOP for unknown token=%s ignored",
                    msg.telemetry_token,
                )
                return
            await pipeline.apply_control(msg)
            return

        try:
            pipeline = await self.ensure_session(
                msg.telemetry_token,
                feed_mode="internal",
            )
        except SessionCapacityError:
            logger.warning(
                "Control dropped: capacity full token=%s command=%s",
                msg.telemetry_token,
                msg.command,
            )
            return
        await pipeline.apply_control(msg)

    def list_status(self) -> list[dict[str, Any]]:
        
        return [p.status_snapshot() for p in self._sessions.values()]

    def aggregate_health(self) -> dict[str, Any]:
        
        sessions = self.list_status()
        packets = sum(int(s.get("packets_published", 0)) for s in sessions)
        return {
            "active_count": len(sessions),
            "max_sessions": self.max_sessions,
            "packets_published": packets,
            "dataset_profiles": (
                sorted(self.dataset_records.keys())
                if self.dataset_records is not None
                else []
            ),
            "profile_record_ids": dict(PROFILE_RECORDS),
            "sessions": [
                {
                    "telemetry_token": s["telemetry_token"],
                    "feed_mode": s["feed_mode"],
                    "running": s["running"],
                    "packets_published": s["packets_published"],
                    "generator_running": s.get("generator", {}).get("running"),
                    "requested_mode": s.get("generator", {}).get("requested_mode"),
                }
                for s in sessions
            ],
        }
