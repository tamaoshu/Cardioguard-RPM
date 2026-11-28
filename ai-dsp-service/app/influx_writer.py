

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import UUID

from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import ASYNCHRONOUS

logger = logging.getLogger(__name__)

class InfluxWriter:
    

    def __init__(self, url: str, token: str, org: str, bucket: str) -> None:
        self.url = url
        self.token = token
        self.org = org
        self.bucket = bucket
        self._client: InfluxDBClient | None = None
        self._write_api: Any = None
        self.points_written: int = 0

    async def start(self) -> None:
        
        self._client = InfluxDBClient(url=self.url, token=self.token, org=self.org)
        self._write_api = self._client.write_api(write_options=ASYNCHRONOUS)
        logger.info("InfluxDB writer ready (org=%s bucket=%s)", self.org, self.bucket)

    async def stop(self) -> None:
        
        if self._write_api is not None:
            self._write_api.close()
            self._write_api = None
        if self._client is not None:
            self._client.close()
            self._client = None

    def _require_api(self) -> Any:
        if self._write_api is None:
            raise RuntimeError("Influx writer is not started")
        return self._write_api

    async def write_waveform_chunk(
        self,
        telemetry_token: UUID,
        signal_source: str,
        raw: Sequence[float],
        filtered: Sequence[float],
        ground_truth: str,
        timestamp_ms: int,
    ) -> None:
        
        api = self._require_api()
        token = str(telemetry_token)
        base = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
        points: list[Point] = []
        n = min(len(raw), len(filtered))
        for i in range(n):
            
            ts = datetime.fromtimestamp(
                base.timestamp() + i * 0.01, tz=timezone.utc
            )
            point = (
                Point("signal_waveform")
                .tag("telemetry_token", token)
                .tag("signal_source", signal_source)
                .field("raw_mv", float(raw[i]))
                .field("filtered_mv", float(filtered[i]))
                .field("ground_truth", str(ground_truth))
                .time(ts)
            )
            points.append(point)
        if points:
            api.write(bucket=self.bucket, org=self.org, record=points)
            self.points_written += len(points)

    async def write_cardiac_metrics(
        self,
        telemetry_token: UUID,
        predicted_class: str,
        hr_bpm: float,
        sdnn: float,
        rmssd: float,
        confidence: float,
        sqi: float,
        inference_latency_ms: float,
        timestamp_ms: int,
    ) -> None:
        
        api = self._require_api()
        ts = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
        point = (
            Point("cardiac_metrics")
            .tag("telemetry_token", str(telemetry_token))
            .tag("predicted_class", predicted_class)
            .field("hr_bpm", float(hr_bpm))
            .field("sdnn", float(sdnn))
            .field("rmssd", float(rmssd))
            .field("confidence", float(confidence))
            .field("sqi", float(sqi))
            .field("inference_latency_ms", float(inference_latency_ms))
            .time(ts)
        )
        api.write(bucket=self.bucket, org=self.org, record=point)
        self.points_written += 1
