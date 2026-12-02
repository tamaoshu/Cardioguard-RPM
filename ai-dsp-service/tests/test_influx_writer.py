from __future__ import annotations

from uuid import UUID
from unittest.mock import MagicMock, patch

import pytest

from app.influx_writer import InfluxWriter

TOKEN = UUID("9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d")


@pytest.mark.asyncio
async def test_start_stop_and_write_paths() -> None:
    writer = InfluxWriter(
        url="http://localhost:8086",
        token="t",
        org="org",
        bucket="bucket",
    )
    write_api = MagicMock()
    client = MagicMock()
    client.write_api.return_value = write_api

    with patch("app.influx_writer.InfluxDBClient", return_value=client) as ctor:
        await writer.start()
        ctor.assert_called_once()
        assert writer.points_written == 0

        await writer.write_waveform_chunk(
            telemetry_token=TOKEN,
            signal_source="synthetic",
            raw=[0.1, 0.2],
            filtered=[0.11, 0.21],
            ground_truth="NORMAL",
            timestamp_ms=1_700_000_000_000,
        )
        assert writer.points_written == 2
        assert write_api.write.called

        await writer.write_cardiac_metrics(
            telemetry_token=TOKEN,
            predicted_class="ARRHYTHMIA",
            hr_bpm=80.0,
            sdnn=40.0,
            rmssd=25.0,
            confidence=0.9,
            sqi=0.95,
            inference_latency_ms=12.0,
            timestamp_ms=1_700_000_000_100,
        )
        assert writer.points_written == 3

        await writer.stop()
        write_api.close.assert_called_once()
        client.close.assert_called_once()
        assert writer._write_api is None
        assert writer._client is None


@pytest.mark.asyncio
async def test_write_requires_start() -> None:
    writer = InfluxWriter("http://x", "t", "o", "b")
    with pytest.raises(RuntimeError, match="not started"):
        await writer.write_cardiac_metrics(
            telemetry_token=TOKEN,
            predicted_class="NORMAL",
            hr_bpm=70.0,
            sdnn=1.0,
            rmssd=1.0,
            confidence=0.5,
            sqi=0.5,
            inference_latency_ms=1.0,
            timestamp_ms=0,
        )


@pytest.mark.asyncio
async def test_empty_waveform_does_not_write() -> None:
    writer = InfluxWriter("http://x", "t", "o", "b")
    write_api = MagicMock()
    writer._write_api = write_api

    await writer.write_waveform_chunk(
        telemetry_token=TOKEN,
        signal_source="edge",
        raw=[],
        filtered=[],
        ground_truth="NORMAL",
        timestamp_ms=0,
    )
    write_api.write.assert_not_called()
    assert writer.points_written == 0
