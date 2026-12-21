

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Literal, Sequence
from uuid import UUID

from app.dsp_pipeline import ECGRingBuffer
from app.generator import SessionGenerator
from app.inference_engine import CardioInferenceEngine
from app.influx_writer import InfluxWriter
from app.kafka_io import KafkaBridge
from app.schemas import (
    AnalysisBlock,
    ControlMessage,
    ProcessedMessage,
    SignalSource,
    WaveformChunk,
    map_gt_to_contract,
    map_pred_to_contract,
    map_rhythm_to_internal,
)

logger = logging.getLogger(__name__)

FeedMode = Literal["internal", "external"]

class TelemetryPipeline:
    

    def __init__(
        self,
        telemetry_token: UUID,
        generator: SessionGenerator,
        buffer: ECGRingBuffer,
        engine: CardioInferenceEngine,
        kafka: KafkaBridge | None,
        influx: InfluxWriter | None,
        *,
        chunk_size: int = 10,
        chunk_interval_ms: int = 100,
        engine_lock: asyncio.Lock | None = None,
        feed_mode: FeedMode = "internal",
    ) -> None:
        self.telemetry_token = telemetry_token
        self.generator = generator
        self.buffer = buffer
        self.engine = engine
        self.kafka = kafka
        self.influx = influx
        self.chunk_size = chunk_size
        self.chunk_interval_ms = chunk_interval_ms
        self.engine_lock = engine_lock if engine_lock is not None else asyncio.Lock()
        self.feed_mode: FeedMode = feed_mode
        self._tasks: list[asyncio.Task[None]] = []
        self._running = False
        self.packets_published: int = 0
        self.last_analysis: dict[str, Any] | None = None
        self._last_gt: str = "NORMAL"

    @property
    def running(self) -> bool:
        
        return self._running

    async def start(self, *, feed_mode: FeedMode | None = None) -> None:
        
        if feed_mode is not None:
            self.feed_mode = feed_mode
        if self._running:
            await self.set_feed_mode(self.feed_mode)
            return
        self._running = True
        if self.feed_mode == "internal":
            if self.generator.running is False:
                await self.generator.start()
        else:
            await self.generator.stop()
        self._tasks.append(
            asyncio.create_task(self._emit_loop(), name=f"emit-{self.telemetry_token}")
        )
        logger.info(
            "Pipeline started for token=%s feed_mode=%s",
            self.telemetry_token,
            self.feed_mode,
        )

    async def stop(self) -> None:
        
        self._running = False
        await self.generator.stop()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.clear()

    async def set_feed_mode(self, mode: FeedMode) -> None:
        
        previous = self.feed_mode
        self.feed_mode = mode
        if mode == "external":
            await self.generator.stop()
        else:
            await self.generator.start()
        if previous != mode:
            await self.buffer.reset_preview_state()
            logger.info(
                "Session %s feed_mode %s → %s",
                self.telemetry_token,
                previous,
                mode,
            )

    async def handle_control_dict(self, payload: dict[str, Any]) -> None:
        
        msg = ControlMessage.model_validate(payload)
        if msg.telemetry_token != self.telemetry_token:
            logger.debug(
                "Ignoring control for other token %s",
                msg.telemetry_token,
            )
            return
        await self.apply_control(msg)

    async def apply_control(self, msg: ControlMessage) -> dict[str, Any]:
        prev_mode = self.generator.mode
        if msg.command in {
            "START_GENERATOR",
            "UPDATE_GENERATOR",
            "SWITCH_MODE",
        }:
            await self.set_feed_mode("internal")
        rhythm = None
        if msg.params.rhythm_type is not None:
            rhythm = map_rhythm_to_internal(msg.params.rhythm_type)
        status = await self.generator.apply_control(
            command=msg.command,
            mode=msg.mode,
            bpm=msg.params.bpm,
            rhythm_type=rhythm,
            noise_level=msg.params.noise_level,
            baseline_drift=msg.params.baseline_drift,
            profile=msg.params.profile,
        )
        if (
            msg.command in {"START_GENERATOR", "STOP_GENERATOR"}
            or (msg.command == "SWITCH_MODE" and self.generator.mode != prev_mode)
            or (msg.mode is not None and msg.mode != prev_mode)
        ):
            await self.buffer.reset_preview_state()
        logger.info(
            "Control applied token=%s command=%s mode=%s params=%s",
            self.telemetry_token,
            msg.command,
            msg.mode,
            msg.params.model_dump(),
        )
        return status

    async def _emit_loop(self) -> None:
        
        interval = max(self.chunk_interval_ms, 1) / 1000.0
        while self._running:
            started = time.perf_counter()
            try:
                if self.feed_mode == "internal" and self.generator.running:
                    await self._tick()
            except Exception:
                logger.exception("Emit tick failed token=%s", self.telemetry_token)
            elapsed = time.perf_counter() - started
            await asyncio.sleep(max(0.0, interval - elapsed))

    async def _tick(self) -> None:
        
        batch = await self.generator.next_batch(self.chunk_size)
        raw_list = [float(x) for x in batch.samples.tolist()]
        signal_source: SignalSource = (
            "synthetic" if self.generator.mode == "synthetic" else "dataset"
        )
        await self.process_chunk(
            raw_list,
            ground_truth_label=batch.ground_truth_label,
            signal_source=signal_source,
        )

    async def ingest_raw_chunk(
        self,
        samples: Sequence[float],
        *,
        ground_truth_label: str | None = None,
        timestamp_ms: int | None = None,
    ) -> None:
        
        if self.feed_mode != "external":
            raise RuntimeError(
                f"Session {self.telemetry_token} is not in external feed_mode"
            )
        label = ground_truth_label if ground_truth_label else "normal"
        await self.process_chunk(
            samples,
            ground_truth_label=label,
            signal_source="edge",
            timestamp_ms=timestamp_ms,
        )

    async def process_chunk(
        self,
        samples: Sequence[float],
        *,
        ground_truth_label: str,
        signal_source: SignalSource,
        timestamp_ms: int | None = None,
    ) -> None:
        
        raw_list = [float(x) for x in samples]
        if not raw_list:
            return
        await self.buffer.append_samples(raw_list)
        filtered_list = await self.buffer.filter_chunk_preview(raw_list)

        gt_contract = map_gt_to_contract(ground_truth_label)
        self._last_gt = gt_contract
        ts = int(timestamp_ms) if timestamp_ms is not None else int(time.time() * 1000)

        analysis = AnalysisBlock(
            window_ready=False,
            ground_truth_class=gt_contract,
        )

        if await self.buffer.consume_step():
            window = await self.buffer.get_window_result()
            if window.unreliable:
                analysis = AnalysisBlock(
                    window_ready=True,
                    hr_bpm=window.metrics.heart_rate_bpm,
                    sdnn_ms=window.metrics.sdnn_ms,
                    rmssd_ms=window.metrics.rmssd_ms,
                    sqi=window.sqi,
                    predicted_class="UNRELIABLE_NOISE",
                    probabilities={
                        "NORMAL": 0.0,
                        "ARRHYTHMIA": 0.0,
                        "NOISE": 1.0,
                    },
                    ground_truth_class=gt_contract,
                    is_match=(gt_contract == "NOISE"),
                    inference_latency_ms=0.0,
                    alert_blocked=True,
                )
            else:
                async with self.engine_lock:
                    result = await asyncio.to_thread(self.engine.predict, window.tensor)
                predicted = map_pred_to_contract(result.class_name)
                analysis = AnalysisBlock(
                    window_ready=True,
                    hr_bpm=window.metrics.heart_rate_bpm,
                    sdnn_ms=window.metrics.sdnn_ms,
                    rmssd_ms=window.metrics.rmssd_ms,
                    sqi=window.sqi,
                    predicted_class=predicted,
                    probabilities=result.probabilities,
                    ground_truth_class=gt_contract,
                    is_match=(predicted == gt_contract),
                    inference_latency_ms=result.latency_ms,
                    alert_blocked=False,
                    attention_weights=result.attention_weights,
                )
                if self.influx is not None:
                    confidence = float(
                        result.probabilities.get(predicted, 0.0)
                    )
                    await self.influx.write_cardiac_metrics(
                        telemetry_token=self.telemetry_token,
                        predicted_class=predicted,
                        hr_bpm=analysis.hr_bpm,
                        sdnn=analysis.sdnn_ms,
                        rmssd=analysis.rmssd_ms,
                        confidence=confidence,
                        sqi=analysis.sqi,
                        inference_latency_ms=analysis.inference_latency_ms,
                        timestamp_ms=ts,
                    )

        message = ProcessedMessage(
            telemetry_token=self.telemetry_token,
            timestamp_ms=ts,
            waveform_chunk=WaveformChunk(raw=raw_list, filtered=filtered_list),
            analysis=analysis,
            signal_source=signal_source,
        )
        payload = message.to_kafka_dict()
        self.last_analysis = payload
        self.packets_published += 1

        if self.kafka is not None:
            await self.kafka.publish_processed(
                payload, key=str(self.telemetry_token)
            )

        if self.influx is not None:
            await self.influx.write_waveform_chunk(
                telemetry_token=self.telemetry_token,
                signal_source=message.signal_source,
                raw=raw_list,
                filtered=filtered_list,
                ground_truth=gt_contract,
                timestamp_ms=ts,
            )

    def status_snapshot(self) -> dict[str, Any]:
        
        return {
            "telemetry_token": str(self.telemetry_token),
            "feed_mode": self.feed_mode,
            "running": self._running,
            "generator": self.generator.status(),
            "packets_published": self.packets_published,
            "buffer_samples": self.buffer.count,
            "last_analysis": self.last_analysis,
        }
