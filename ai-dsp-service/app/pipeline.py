
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any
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
    WaveformChunk,
    map_gt_to_contract,
    map_pred_to_contract,
    map_rhythm_to_internal,
)

logger = logging.getLogger(__name__)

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
    ) -> None:
        self.telemetry_token = telemetry_token
        self.generator = generator
        self.buffer = buffer
        self.engine = engine
        self.kafka = kafka
        self.influx = influx
        self.chunk_size = chunk_size
        self.chunk_interval_ms = chunk_interval_ms
        self._tasks: list[asyncio.Task[None]] = []
        self._running = False
        self.packets_published: int = 0
        self.last_analysis: dict[str, Any] | None = None
        self._last_gt: str = "NORMAL"

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.generator.running is False:
            await self.generator.start()
        self._tasks.append(asyncio.create_task(self._emit_loop(), name="emit-loop"))
        if self.kafka is not None:
            self._tasks.append(
                asyncio.create_task(
                    self.kafka.run_control_handler(self.handle_control_dict),
                    name="control-handler",
                )
            )
        logger.info("Pipeline started for token=%s", self.telemetry_token)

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
        logger.info(
            "Control applied command=%s mode=%s params=%s",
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
                if self.generator.running:
                    await self._tick()
            except Exception:
                logger.exception("Emit tick failed")
            elapsed = time.perf_counter() - started
            await asyncio.sleep(max(0.0, interval - elapsed))

    async def _tick(self) -> None:
        batch = await self.generator.next_batch(self.chunk_size)
        raw_list = [float(x) for x in batch.samples.tolist()]
        await self.buffer.append_samples(raw_list)
        filtered_list = await self.buffer.filter_chunk_preview(raw_list)

        gt_contract = map_gt_to_contract(batch.ground_truth_label)
        self._last_gt = gt_contract
        timestamp_ms = int(time.time() * 1000)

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
                result = self.engine.predict(window.tensor)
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
                        timestamp_ms=timestamp_ms,
                    )

        message = ProcessedMessage(
            telemetry_token=self.telemetry_token,
            timestamp_ms=timestamp_ms,
            waveform_chunk=WaveformChunk(raw=raw_list, filtered=filtered_list),
            analysis=analysis,
            signal_source="synthetic" if self.generator.mode == "synthetic" else "dataset",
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
                timestamp_ms=timestamp_ms,
            )
