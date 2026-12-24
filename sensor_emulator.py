from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from preprocess_data import load_ecg_signal, resample_signal
from synthetic_generator import (
    VALID_RHYTHMS,
    DatasetReplaySource,
    SignalBatch,
    SourceMode,
    SyntheticParams,
    SyntheticSignalEngine,
)

logger = logging.getLogger(__name__)

FS_TARGET: Final[int] = 100
DEFAULT_BATCH: Final[int] = 10
DEFAULT_INTERVAL_MS: Final[int] = 100
MITBIH_ADC_ZERO: Final[float] = 1024.0
MITBIH_ADC_GAIN: Final[float] = 200.0  # 200 ADU/mV (MIT-BIH 11-bit ADC)
RECONNECT_SEC: Final[float] = 2.0
DEFAULT_CONTROL_HOST: Final[str] = "127.0.0.1"
DEFAULT_CONTROL_PORT: Final[int] = 8001
DEFAULT_DSP_HOST: Final[str] = "127.0.0.1"
DEFAULT_DSP_PORT: Final[int] = 8081
DEFAULT_TELEMETRY_TOKEN: Final[str] = "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d"
DEFAULT_TELEMETRY_WS_SECRET: Final[str] = "cardioguard-telemetry-ws-dev-secret"
DEFAULT_TELEMETRY_WS_TTL_SEC: Final[int] = 3600

PROFILE_RECORDS: Final[dict[str, int]] = {
    "normal": 100,
    "arrhythmia": 232,
    "noise": 105,
}

SCENARIO_TIMELINES: Final[dict[str, list[tuple[float, str, str]]]] = {
    "paroxysm": [
        (20.0, "normal", "Normal Baseline"),
        (50.0, "arrhythmia", "AFib Episode"),
        (80.0, "normal", "Normal Baseline"),
    ],
    "motion_artifact": [
        (20.0, "normal", "Normal Baseline"),
        (35.0, "noise", "Noise / Motion Artifact"),
        (50.0, "normal", "Normal Baseline"),
    ],
}

SCENARIO_TOTAL_S: Final[dict[str, float]] = {
    name: phases[-1][0] for name, phases in SCENARIO_TIMELINES.items()
}

@dataclass
class StreamStats:

    packets_sent: int = 0
    samples_sent: int = 0
    started_at: float = field(default_factory=time.perf_counter)
    stopped_at: float | None = None

    def mark_stop(self) -> None:
        if self.stopped_at is None:
            self.stopped_at = time.perf_counter()

    @property
    def elapsed_sec(self) -> float:
        end = self.stopped_at if self.stopped_at is not None else time.perf_counter()
        return max(0.0, end - self.started_at)

    def record_packet(self, n_samples: int) -> None:
        self.packets_sent += 1
        self.samples_sent += n_samples

def resolve_record_id(profile: str, record_id: int | None = None) -> int:
    if record_id is not None:
        return int(record_id)
    if profile not in PROFILE_RECORDS:
        raise ValueError(
            f"Unknown profile {profile!r}. Expected one of {sorted(PROFILE_RECORDS)}"
        )
    return PROFILE_RECORDS[profile]

def adc_to_mv(signal: np.ndarray) -> np.ndarray:
    """Convert MIT-BIH 11-bit ADC counts (zero=1024, gain=200 ADU/mV) to millivolts (mV)."""
    arr = np.asarray(signal, dtype=np.float64)
    return (arr - MITBIH_ADC_ZERO) / MITBIH_ADC_GAIN


def load_raw_telemetry(raw_dir: Path, record_id: int) -> np.ndarray:
    csv_path = Path(raw_dir) / f"{record_id}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Recording not found: {csv_path}")
    signal_mv = adc_to_mv(load_ecg_signal(csv_path))
    signal_rs = resample_signal(signal_mv)
    if signal_rs.size == 0:
        raise ValueError(f"Empty resampled signal for record {record_id}")
    logger.info(
        "Loaded record %d: %d samples @ %d Hz (mV, unfiltered)",
        record_id,
        signal_rs.size,
        FS_TARGET,
    )
    return np.asarray(signal_rs, dtype=np.float64)

def iter_batches(
    signal: np.ndarray,
    batch_size: int,
    *,
    loop: bool,
    start_index: int = 0,
) -> Iterator[tuple[int, np.ndarray]]:
    if signal.ndim != 1:
        raise ValueError(f"Expected 1-D signal, got shape {signal.shape}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = int(signal.shape[0])
    if n < batch_size and not loop:
        raise ValueError(
            f"Signal length {n} is shorter than batch_size {batch_size}"
        )
    if n == 0:
        raise ValueError("Cannot iterate batches over an empty signal")

    cursor = int(start_index) % n
    while True:
        end = cursor + batch_size
        if end <= n:
            batch = signal[cursor:end]
            cursor = end
        elif loop:
            first = signal[cursor:]
            need = batch_size - first.size
            second = signal[:need]
            batch = np.concatenate([first, second])
            cursor = need
        else:
            return

        yield cursor, batch
        if not loop and cursor >= n:
            return

def build_payload(
    record_id: int,
    samples: np.ndarray,
    sampling_rate: int = FS_TARGET,
    *,
    ground_truth_label: str | None = None,
) -> dict[str, Any]:
    """Build a RawIngestPacket JSON dict.

    Contract: ``samples`` must be in millivolts (mV). The server does NOT
    rescale incoming packets, and ``compute_sqi`` rejects filtered windows
    with ``max(|x|) >= 5.0`` mV (``AMPLITUDE_CLIP = 5.0``).
    """
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    payload: dict[str, Any] = {
        "record_id": int(record_id),
        "timestamp": float(time.time()),
        "sampling_rate": int(sampling_rate),
        "samples": [float(x) for x in arr.tolist()],
    }
    if ground_truth_label is not None:
        payload["ground_truth_label"] = str(ground_truth_label)
    return payload

async def _pace_until(next_deadline: float) -> float:
    delay = next_deadline - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    return time.perf_counter()

def _scenario_phase_at(
    scenario: str,
    elapsed_s: float,
) -> tuple[str, str, float, float] | None:
    phases = SCENARIO_TIMELINES.get(scenario)
    if not phases:
        return None
    total = SCENARIO_TOTAL_S[scenario]
    if elapsed_s >= total:
        return None
    prev_end = 0.0
    for end_s, profile, label in phases:
        if elapsed_s < end_s:
            return profile, label, end_s - elapsed_s, total
        prev_end = end_s
    _ = prev_end
    return None

class EmulatorRuntime:
    def __init__(
        self,
        records: dict[str, np.ndarray],
        *,
        initial_profile: str = "normal",
        initial_mode: SourceMode = "dataset",
    ) -> None:
        if initial_profile not in records:
            raise ValueError(f"Unknown initial profile {initial_profile!r}")
        self._records = records
        self._lock = asyncio.Lock()
        self.mode: SourceMode = initial_mode
        self.dataset_source = DatasetReplaySource(
            records=records,
            profile_record_ids=dict(PROFILE_RECORDS),
            initial_profile=initial_profile,
            sample_rate=FS_TARGET,
        )
        self.synthetic_source = SyntheticSignalEngine(
            sample_rate=FS_TARGET,
            params=SyntheticParams(),
            seed=42,
        )
        self.active_scenario: str | None = None
        self.scenario_t0: float | None = None
        self.started_at: float = time.perf_counter()
        self.ws_connected: bool = False
        self._last_ground_truth: str = "normal"

    @property
    def current_profile(self) -> str:
        if self.mode == "synthetic":
            return str(self.synthetic_source.params.rhythm_type)
        return self.dataset_source.current_profile

    @property
    def noise_level(self) -> float:
        if self.mode == "synthetic":
            return float(self.synthetic_source.params.noise_level)
        return float(self.dataset_source.noise_level)

    def status(self) -> dict[str, Any]:
        now = time.perf_counter()
        uptime = max(0.0, now - self.started_at)
        phase_label: str | None = None
        phase_remaining: float | None = None
        scenario_elapsed: float | None = None
        profile = self.current_profile

        if (
            self.mode == "dataset"
            and self.active_scenario is not None
            and self.scenario_t0 is not None
        ):
            elapsed = now - self.scenario_t0
            scenario_elapsed = float(elapsed)
            phase = _scenario_phase_at(self.active_scenario, elapsed)
            if phase is None:
                profile = self.dataset_source.current_profile
            else:
                profile, phase_label, phase_remaining, _ = phase

        body: dict[str, Any] = {
            "mode": self.mode,
            "current_profile": profile,
            "active_scenario": self.active_scenario if self.mode == "dataset" else None,
            "scenario_phase": phase_label,
            "scenario_phase_remaining_s": (
                None if phase_remaining is None else round(float(phase_remaining), 2)
            ),
            "scenario_elapsed_s": (
                None if scenario_elapsed is None else round(float(scenario_elapsed), 2)
            ),
            "noise_injection_level": float(self.noise_level),
            "uptime_seconds": round(float(uptime), 2),
            "ws_connected": bool(self.ws_connected),
            "ground_truth_label": self._last_ground_truth,
            "synthetic_params": self.synthetic_source.params.as_dict(),
        }
        return body

    async def set_source(self, mode: str) -> dict[str, Any]:
        if mode not in ("dataset", "synthetic"):
            raise ValueError(
                f"mode must be 'dataset' or 'synthetic', got {mode!r}"
            )
        async with self._lock:
            if mode == self.mode:
                return self.status()
            if mode == "synthetic":
                if self.active_scenario is not None:
                    logger.info(
                        "Aborting scenario %s due to set_source(synthetic)",
                        self.active_scenario,
                    )
                self.active_scenario = None
                self.scenario_t0 = None
            self.mode = mode  # type: ignore[assignment]
            logger.info("Signal source switched to %s", mode)
        return self.status()

    async def set_synthetic_params(
        self,
        *,
        bpm: float | None = None,
        rhythm_type: str | None = None,
        noise_level: float | None = None,
        baseline_drift: bool | None = None,
    ) -> dict[str, Any]:
        if self.mode != "synthetic":
            raise ValueError(
                "set_synthetic_params requires mode='synthetic'; "
                "call /set_source first"
            )
        kwargs: dict[str, Any] = {}
        if bpm is not None:
            kwargs["bpm"] = bpm
        if rhythm_type is not None:
            kwargs["rhythm_type"] = rhythm_type
        if noise_level is not None:
            kwargs["noise_level"] = noise_level
        if baseline_drift is not None:
            kwargs["baseline_drift"] = baseline_drift
        if kwargs:
            await self.synthetic_source.update_params(**kwargs)
        return self.status()

    async def set_profile(self, profile: str) -> dict[str, Any]:
        if self.mode != "dataset":
            raise ValueError(
                "set_profile is only valid in dataset mode; "
                "use /set_synthetic_params for synthetic rhythm"
            )
        if profile not in self._records:
            raise ValueError(
                f"Unknown profile {profile!r}. Expected one of {sorted(self._records)}"
            )
        async with self._lock:
            if self.active_scenario is not None:
                logger.info("Aborting scenario %s due to set_profile", self.active_scenario)
            self.active_scenario = None
            self.scenario_t0 = None
        await self.dataset_source.set_profile(profile)
        return self.status()

    async def set_noise(self, level: float) -> dict[str, Any]:
        
        if self.mode == "synthetic":
            await self.synthetic_source.update_params(noise_level=float(level))
        else:
            await self.dataset_source.set_noise(level)
        return self.status()

    async def run_scenario(self, scenario: str) -> dict[str, Any]:
        if self.mode != "dataset":
            raise ValueError("run_scenario is only valid in dataset mode")
        if scenario not in SCENARIO_TIMELINES:
            raise ValueError(
                f"Unknown scenario {scenario!r}. Expected one of "
                f"{sorted(SCENARIO_TIMELINES)}"
            )
        async with self._lock:
            self.active_scenario = scenario
            self.scenario_t0 = time.perf_counter()
            first_profile = SCENARIO_TIMELINES[scenario][0][1]
            logger.info("Started scenario %s", scenario)
        await self.dataset_source.set_profile(first_profile)
        return self.status()

    async def stop_scenario(self) -> dict[str, Any]:
        async with self._lock:
            if self.active_scenario is not None:
                logger.info("Stopped scenario %s", self.active_scenario)
            self.active_scenario = None
            self.scenario_t0 = None
        return self.status()

    async def next_batch(self, n: int) -> SignalBatch:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        if self.mode == "synthetic":
            batch = await self.synthetic_source.next_batch(n)
            self._last_ground_truth = batch.ground_truth_label
            return batch

        target_profile: str | None = None
        async with self._lock:
            if self.active_scenario is not None and self.scenario_t0 is not None:
                elapsed = time.perf_counter() - self.scenario_t0
                phase = _scenario_phase_at(self.active_scenario, elapsed)
                if phase is None:
                    self.active_scenario = None
                    self.scenario_t0 = None
                else:
                    target_profile, _, _, _ = phase

        if target_profile is not None and target_profile != self.dataset_source.current_profile:
            await self.dataset_source.set_profile(target_profile)

        batch = await self.dataset_source.next_batch(n)
        self._last_ground_truth = batch.ground_truth_label
        return batch

def preload_all_profiles(raw_dir: Path) -> dict[str, np.ndarray]:
    records: dict[str, np.ndarray] = {}
    for profile, record_id in PROFILE_RECORDS.items():
        records[profile] = load_raw_telemetry(raw_dir, record_id)
    return records

async def stream_from_runtime(
    url: str,
    runtime: EmulatorRuntime,
    *,
    batch_size: int,
    interval_ms: float,
    stats: StreamStats,
    max_packets: int | None = None,
) -> None:
    try:
        import websockets
        from websockets.exceptions import ConnectionClosed
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "Missing dependency 'websockets'. Install with: pip install websockets"
        ) from exc

    interval_sec = interval_ms / 1000.0
    logger.info(
        "WebSocket streaming -> %s | batch=%d interval=%.1f ms (persistent session)",
        url,
        batch_size,
        interval_ms,
    )

    while True:
        try:
            logger.info("Connecting to %s ...", url)
            async with websockets.connect(url) as ws:
                runtime.ws_connected = True
                logger.info("Connected to %s", url)
                next_deadline = time.perf_counter()
                while True:
                    await _pace_until(next_deadline)
                    next_deadline += interval_sec

                    batch = await runtime.next_batch(batch_size)
                    payload = build_payload(
                        batch.record_id,
                        batch.samples,
                        ground_truth_label=batch.ground_truth_label,
                    )
                    await ws.send(json.dumps(payload))
                    stats.record_packet(batch.samples.size)

                    if stats.packets_sent == 1 or stats.packets_sent % 100 == 0:
                        st = runtime.status()
                        logger.info(
                            "sent packets=%d mode=%s profile=%s scenario=%s noise=%.2f gt=%s",
                            stats.packets_sent,
                            st["mode"],
                            st["current_profile"],
                            st["active_scenario"],
                            st["noise_injection_level"],
                            batch.ground_truth_label,
                        )

                    if max_packets is not None and stats.packets_sent >= max_packets:
                        runtime.ws_connected = False
                        return
        except asyncio.CancelledError:
            runtime.ws_connected = False
            raise
        except (ConnectionClosed, OSError, TimeoutError) as exc:
            runtime.ws_connected = False
            logger.warning(
                "WebSocket unavailable (%s). Retrying in %.1f s ...",
                exc,
                RECONNECT_SEC,
            )
            await asyncio.sleep(RECONNECT_SEC)
        except Exception as exc:  # noqa: BLE001
            runtime.ws_connected = False
            logger.warning(
                "Unexpected WebSocket error (%s: %s). Retrying in %.1f s ...",
                type(exc).__name__,
                exc,
                RECONNECT_SEC,
            )
            await asyncio.sleep(RECONNECT_SEC)

async def stream_dry_run_runtime(
    runtime: EmulatorRuntime,
    *,
    batch_size: int,
    interval_ms: float,
    stats: StreamStats,
    max_packets: int | None = None,
) -> None:
    interval_sec = interval_ms / 1000.0
    next_deadline = time.perf_counter()
    packet_idx = 0
    logger.info(
        "Dry-run streaming from runtime | batch=%d interval=%.1f ms",
        batch_size,
        interval_ms,
    )
    while True:
        await _pace_until(next_deadline)
        next_deadline += interval_sec
        batch = await runtime.next_batch(batch_size)
        payload = build_payload(
            batch.record_id,
            batch.samples,
            ground_truth_label=batch.ground_truth_label,
        )
        stats.record_packet(batch.samples.size)
        packet_idx += 1
        logger.info(
            "packet=%d record=%d shape=%s mode=%s profile=%s gt=%s",
            packet_idx,
            batch.record_id,
            batch.samples.shape,
            runtime.mode,
            runtime.current_profile,
            batch.ground_truth_label,
        )
        if packet_idx == 1 or packet_idx % 50 == 0:
            logger.debug("payload=%s", json.dumps(payload))
        if max_packets is not None and packet_idx >= max_packets:
            break

def create_control_app(runtime: EmulatorRuntime) -> Any:
    from aiohttp import web

    async def handle_status(_request: web.Request) -> web.Response:
        return web.json_response(runtime.status())

    async def handle_set_profile(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        profile = body.get("profile")
        if not isinstance(profile, str):
            return web.json_response({"error": "profile must be a string"}, status=400)
        try:
            status = await runtime.set_profile(profile)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(status)

    async def handle_set_noise(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        level = body.get("level")
        try:
            level_f = float(level)
        except (TypeError, ValueError):
            return web.json_response({"error": "level must be a float"}, status=400)
        status = await runtime.set_noise(level_f)
        return web.json_response(status)

    async def handle_run_scenario(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        scenario = body.get("scenario")
        if not isinstance(scenario, str):
            return web.json_response({"error": "scenario must be a string"}, status=400)
        try:
            status = await runtime.run_scenario(scenario)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(status)

    async def handle_stop_scenario(_request: web.Request) -> web.Response:
        status = await runtime.stop_scenario()
        return web.json_response(status)

    async def handle_set_source(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        mode = body.get("mode")
        if not isinstance(mode, str):
            return web.json_response({"error": "mode must be a string"}, status=400)
        try:
            status = await runtime.set_source(mode)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(status)

    async def handle_set_synthetic_params(request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": "invalid JSON body"}, status=400)
        if not isinstance(body, dict):
            return web.json_response({"error": "body must be a JSON object"}, status=400)

        kwargs: dict[str, Any] = {}
        if "bpm" in body:
            try:
                kwargs["bpm"] = float(body["bpm"])
            except (TypeError, ValueError):
                return web.json_response({"error": "bpm must be a float"}, status=400)
        if "rhythm_type" in body:
            rhythm = body["rhythm_type"]
            if not isinstance(rhythm, str) or rhythm not in VALID_RHYTHMS:
                return web.json_response(
                    {
                        "error": (
                            f"rhythm_type must be one of {sorted(VALID_RHYTHMS)}"
                        )
                    },
                    status=400,
                )
            kwargs["rhythm_type"] = rhythm
        if "noise_level" in body:
            try:
                kwargs["noise_level"] = float(body["noise_level"])
            except (TypeError, ValueError):
                return web.json_response(
                    {"error": "noise_level must be a float"}, status=400
                )
        if "baseline_drift" in body:
            kwargs["baseline_drift"] = bool(body["baseline_drift"])

        try:
            status = await runtime.set_synthetic_params(**kwargs)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(status)

    app = web.Application()
    app.router.add_get("/status", handle_status)
    app.router.add_post("/set_profile", handle_set_profile)
    app.router.add_post("/set_noise", handle_set_noise)
    app.router.add_post("/run_scenario", handle_run_scenario)
    app.router.add_post("/stop_scenario", handle_stop_scenario)
    app.router.add_post("/set_source", handle_set_source)
    app.router.add_post("/set_synthetic_params", handle_set_synthetic_params)
    return app

async def run_control_server(
    runtime: EmulatorRuntime,
    host: str,
    port: int,
) -> None:
    from aiohttp import web

    app = create_control_app(runtime)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host=host, port=port)
    await site.start()
    logger.info("Control API listening on http://%s:%d", host, port)
    try:
        await asyncio.Future()
    finally:
        await runner.cleanup()

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Emulate an edge wearable streaming raw ECG telemetry over WebSocket "
            "with an HTTP simulation control API."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory with MIT-BIH CSV files (default: data/raw)",
    )
    parser.add_argument(
        "--record-id",
        type=int,
        default=None,
        help="Explicit MIT-BIH record ID (overrides --profile for initial profile)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=sorted(PROFILE_RECORDS.keys()),
        default="normal",
        help="Initial patient profile preset (default: normal -> record 100)",
    )
    parser.add_argument(
        "--ws-url",
        type=str,
        default=None,
        help=(
            "Full WebSocket URI override. If omitted, built from "
            "--dsp-host/--dsp-port/--telemetry-token as "
            "ws://HOST:PORT/ws/telemetry/TOKEN"
        ),
    )
    parser.add_argument(
        "--telemetry-token",
        type=str,
        default=DEFAULT_TELEMETRY_TOKEN,
        help=(
            "Patient telemetry_token for DSP ingest path "
            f"(default: {DEFAULT_TELEMETRY_TOKEN})"
        ),
    )
    parser.add_argument(
        "--dsp-host",
        type=str,
        default=DEFAULT_DSP_HOST,
        help=f"ai-dsp-service host (default: {DEFAULT_DSP_HOST})",
    )
    parser.add_argument(
        "--dsp-port",
        type=int,
        default=DEFAULT_DSP_PORT,
        help=f"ai-dsp-service port (default: {DEFAULT_DSP_PORT})",
    )
    parser.add_argument(
        "--telemetry-ws-secret",
        type=str,
        default=os.environ.get("TELEMETRY_WS_SECRET", DEFAULT_TELEMETRY_WS_SECRET),
        help="HMAC secret for /ws/telemetry exp+sig query (env TELEMETRY_WS_SECRET)",
    )
    parser.add_argument(
        "--telemetry-ws-ttl-sec",
        type=int,
        default=int(os.environ.get("TELEMETRY_WS_TTL_SEC", DEFAULT_TELEMETRY_WS_TTL_SEC)),
        help="TTL seconds for ingest WS signature (default: 3600)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH,
        help=f"Samples per packet (default: {DEFAULT_BATCH})",
    )
    parser.add_argument(
        "--interval-ms",
        type=float,
        default=float(DEFAULT_INTERVAL_MS),
        help=f"Transmission interval in ms (default: {DEFAULT_INTERVAL_MS})",
    )
    parser.add_argument(
        "--control-host",
        type=str,
        default=DEFAULT_CONTROL_HOST,
        help=f"HTTP control API bind host (default: {DEFAULT_CONTROL_HOST})",
    )
    parser.add_argument(
        "--control-port",
        type=int,
        default=DEFAULT_CONTROL_PORT,
        help=f"HTTP control API port (default: {DEFAULT_CONTROL_PORT})",
    )
    parser.add_argument(
        "--no-control-api",
        action="store_true",
        help="Disable the HTTP control API (stream only)",
    )
    parser.set_defaults(loop=True)
    parser.add_argument(
        "--loop",
        dest="loop",
        action="store_true",
        help="Loop playback when the recording ends (default: on)",
    )
    parser.add_argument(
        "--no-loop",
        dest="loop",
        action="store_false",
        help="Stop when the recording ends (legacy; runtime always loops profiles)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pace and log packets locally without opening a WebSocket",
    )
    parser.add_argument(
        "--max-packets",
        type=int,
        default=None,
        help="Optional packet cap (useful for dry-run smoke tests)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging",
    )
    return parser.parse_args(argv)

def print_summary(stats: StreamStats) -> None:
    stats.mark_stop()
    print("=== Sensor emulator summary ===")
    print(f"Packets sent : {stats.packets_sent}")
    print(f"Samples sent : {stats.samples_sent}")
    print(f"Elapsed      : {stats.elapsed_sec:.2f} s")
    if stats.elapsed_sec > 0 and stats.samples_sent > 0:
        rate = stats.samples_sent / stats.elapsed_sec
        print(f"Mean rate    : {rate:.1f} samples/s")

def _sign_telemetry_ws(token: str, exp: int, secret: str) -> str:
    payload = f"{token}|{exp}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def resolve_ws_url(args: argparse.Namespace) -> str:
    if args.ws_url:
        return str(args.ws_url)
    token = str(args.telemetry_token).strip()
    if not token:
        raise ValueError("--telemetry-token must be a non-empty UUID string")
    secret = str(getattr(args, "telemetry_ws_secret", DEFAULT_TELEMETRY_WS_SECRET))
    ttl = int(getattr(args, "telemetry_ws_ttl_sec", DEFAULT_TELEMETRY_WS_TTL_SEC))
    exp = int(time.time()) + max(1, ttl)
    sig = _sign_telemetry_ws(token, exp, secret)
    return (
        f"ws://{args.dsp_host}:{int(args.dsp_port)}"
        f"/ws/telemetry/{token}?exp={exp}&sig={sig}"
    )

async def main_async(args: argparse.Namespace, stats: StreamStats) -> None:
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.interval_ms <= 0:
        raise ValueError(f"--interval-ms must be > 0, got {args.interval_ms}")

    ws_url = resolve_ws_url(args)
    initial_profile = args.profile
    if args.record_id is not None:
        inverse = {rid: name for name, rid in PROFILE_RECORDS.items()}
        if args.record_id in inverse:
            initial_profile = inverse[args.record_id]
        else:
            raise ValueError(
                f"--record-id {args.record_id} is not one of "
                f"{sorted(PROFILE_RECORDS.values())}; "
                "dynamic control requires preloaded profiles 100/232/105"
            )

    records = preload_all_profiles(args.raw_dir)
    runtime = EmulatorRuntime(records, initial_profile=initial_profile)

    tasks: list[asyncio.Task[Any]] = []
    try:
        if not args.no_control_api:
            tasks.append(
                asyncio.create_task(
                    run_control_server(
                        runtime,
                        host=args.control_host,
                        port=args.control_port,
                    ),
                    name="control-api",
                )
            )

        if args.dry_run:
            stream_coro = stream_dry_run_runtime(
                runtime,
                batch_size=args.batch_size,
                interval_ms=args.interval_ms,
                stats=stats,
                max_packets=args.max_packets,
            )
        else:
            stream_coro = stream_from_runtime(
                ws_url,
                runtime,
                batch_size=args.batch_size,
                interval_ms=args.interval_ms,
                stats=stats,
                max_packets=args.max_packets,
            )

        tasks.append(asyncio.create_task(stream_coro, name="telemetry-stream"))
        done, pending = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_EXCEPTION,
        )
        for task in done:
            exc = task.exception()
            if exc is not None:
                raise exc
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
    except asyncio.CancelledError:
        logger.info("Streaming cancelled")
        raise
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        stats.mark_stop()

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    stats = StreamStats()
    try:
        asyncio.run(main_async(args, stats))
    except KeyboardInterrupt:
        logger.info("Interrupted by user (SIGINT)")
    finally:
        print_summary(stats)

if __name__ == "__main__":
    main()
