
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np

from preprocess_data import load_ecg_signal, resample_signal

logger = logging.getLogger(__name__)

FS_TARGET: Final[int] = 100
DEFAULT_BATCH: Final[int] = 10
DEFAULT_INTERVAL_MS: Final[int] = 100
RECONNECT_SEC: Final[float] = 2.0
DEFAULT_CONTROL_HOST: Final[str] = "127.0.0.1"
DEFAULT_CONTROL_PORT: Final[int] = 8001

PROFILE_RECORDS: Final[dict[str, int]] = {
    "normal": 100,
    "arrhythmia": 201,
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

def load_raw_telemetry(raw_dir: Path, record_id: int) -> np.ndarray:
    csv_path = Path(raw_dir) / f"{record_id}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Recording not found: {csv_path}")
    signal = load_ecg_signal(csv_path)
    signal_rs = resample_signal(signal)
    if signal_rs.size == 0:
        raise ValueError(f"Empty resampled signal for record {record_id}")
    logger.info(
        "Loaded record %d: %d samples @ %d Hz (raw, unfiltered)",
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
) -> dict[str, Any]:
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    return {
        "record_id": int(record_id),
        "timestamp": float(time.time()),
        "sampling_rate": int(sampling_rate),
        "samples": [float(x) for x in arr.tolist()],
    }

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
    ) -> None:
        if initial_profile not in records:
            raise ValueError(f"Unknown initial profile {initial_profile!r}")
        self._records = records
        self._lock = asyncio.Lock()
        self.current_profile: str = initial_profile
        self.noise_level: float = 0.0
        self.active_scenario: str | None = None
        self.scenario_t0: float | None = None
        self.cursors: dict[str, int] = {name: 0 for name in records}
        self.last_emitted_sample: float | None = None
        self._pending_continuity: bool = False
        self._active_stream_profile: str = initial_profile
        self.started_at: float = time.perf_counter()
        self.ws_connected: bool = False
        self._sample_clock: int = 0
        self._noise_scales: dict[str, float] = {
            name: float(max(1.0, 0.05 * np.std(sig))) for name, sig in records.items()
        }
        self._drift_amps: dict[str, float] = {
            name: float(max(1.0, 0.02 * np.std(sig))) for name, sig in records.items()
        }
        self._rng = np.random.default_rng(42)

    def status(self) -> dict[str, Any]:
        now = time.perf_counter()
        uptime = max(0.0, now - self.started_at)
        phase_label: str | None = None
        phase_remaining: float | None = None
        scenario_elapsed: float | None = None
        profile = self.current_profile

        if self.active_scenario is not None and self.scenario_t0 is not None:
            elapsed = now - self.scenario_t0
            scenario_elapsed = float(elapsed)
            phase = _scenario_phase_at(self.active_scenario, elapsed)
            if phase is None:
                profile = self.current_profile
            else:
                profile, phase_label, phase_remaining, _ = phase

        return {
            "current_profile": profile,
            "active_scenario": self.active_scenario,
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
        }

    async def set_profile(self, profile: str) -> dict[str, Any]:
        if profile not in self._records:
            raise ValueError(
                f"Unknown profile {profile!r}. Expected one of {sorted(self._records)}"
            )
        async with self._lock:
            if self.active_scenario is not None:
                logger.info("Aborting scenario %s due to set_profile", self.active_scenario)
            self.active_scenario = None
            self.scenario_t0 = None
            if profile != self._active_stream_profile:
                self._pending_continuity = True
            self.current_profile = profile
            self._active_stream_profile = profile
        return self.status()

    async def set_noise(self, level: float) -> dict[str, Any]:
        clamped = float(np.clip(level, 0.0, 1.0))
        async with self._lock:
            self.noise_level = clamped
        return self.status()

    async def run_scenario(self, scenario: str) -> dict[str, Any]:
        if scenario not in SCENARIO_TIMELINES:
            raise ValueError(
                f"Unknown scenario {scenario!r}. Expected one of "
                f"{sorted(SCENARIO_TIMELINES)}"
            )
        async with self._lock:
            self.active_scenario = scenario
            self.scenario_t0 = time.perf_counter()
            first_profile = SCENARIO_TIMELINES[scenario][0][1]
            if first_profile != self._active_stream_profile:
                self._pending_continuity = True
            self._active_stream_profile = first_profile
            self.current_profile = first_profile
            logger.info("Started scenario %s", scenario)
        return self.status()

    async def stop_scenario(self) -> dict[str, Any]:
        async with self._lock:
            if self.active_scenario is not None:
                logger.info("Stopped scenario %s", self.active_scenario)
            self.active_scenario = None
            self.scenario_t0 = None
        return self.status()

    def _pull_raw(self, profile: str, n: int) -> np.ndarray:
        signal = self._records[profile]
        length = int(signal.size)
        cursor = int(self.cursors[profile]) % length
        end = cursor + n
        if end <= length:
            batch = signal[cursor:end].copy()
            cursor = end % length
        else:
            first = signal[cursor:]
            need = n - int(first.size)
            second = signal[:need]
            batch = np.concatenate([first, second])
            cursor = need
        self.cursors[profile] = cursor
        return batch

    def _apply_noise(self, profile: str, samples: np.ndarray) -> np.ndarray:
        level = float(self.noise_level)
        if level <= 0.0:
            return samples
        sigma = self._noise_scales[profile]
        amp = self._drift_amps[profile]
        noise = self._rng.normal(0.0, sigma * level, size=samples.shape)
        t0 = self._sample_clock / float(FS_TARGET)
        t = t0 + np.arange(samples.size, dtype=np.float64) / float(FS_TARGET)
        drift = level * amp * np.sin(2.0 * np.pi * 0.3 * t)
        return samples + noise + drift

    async def next_batch(self, n: int) -> tuple[int, np.ndarray]:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        async with self._lock:
            profile = self.current_profile
            if self.active_scenario is not None and self.scenario_t0 is not None:
                elapsed = time.perf_counter() - self.scenario_t0
                phase = _scenario_phase_at(self.active_scenario, elapsed)
                if phase is None:

                    self.active_scenario = None
                    self.scenario_t0 = None
                    profile = self.current_profile
                else:
                    profile, _, _, _ = phase
                    self.current_profile = profile

            if profile != self._active_stream_profile:
                self._pending_continuity = True
                self._active_stream_profile = profile

            samples = self._pull_raw(profile, n)

            if self._pending_continuity and self.last_emitted_sample is not None:
                offset = float(self.last_emitted_sample) - float(samples[0])
                samples = samples + offset
                self._pending_continuity = False
            elif self._pending_continuity:
                self._pending_continuity = False

            samples = self._apply_noise(profile, samples)
            self.last_emitted_sample = float(samples[-1])
            self._sample_clock += int(samples.size)
            record_id = PROFILE_RECORDS[profile]
            return record_id, samples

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

                    record_id, batch = await runtime.next_batch(batch_size)
                    payload = build_payload(record_id, batch)
                    await ws.send(json.dumps(payload))
                    stats.record_packet(batch.size)

                    if stats.packets_sent == 1 or stats.packets_sent % 100 == 0:
                        st = runtime.status()
                        logger.info(
                            "sent packets=%d profile=%s scenario=%s noise=%.2f",
                            stats.packets_sent,
                            st["current_profile"],
                            st["active_scenario"],
                            st["noise_injection_level"],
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
        record_id, batch = await runtime.next_batch(batch_size)
        payload = build_payload(record_id, batch)
        stats.record_packet(batch.size)
        packet_idx += 1
        logger.info(
            "packet=%d record=%d shape=%s profile=%s",
            packet_idx,
            record_id,
            batch.shape,
            runtime.current_profile,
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

    app = web.Application()
    app.router.add_get("/status", handle_status)
    app.router.add_post("/set_profile", handle_set_profile)
    app.router.add_post("/set_noise", handle_set_noise)
    app.router.add_post("/run_scenario", handle_run_scenario)
    app.router.add_post("/stop_scenario", handle_stop_scenario)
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
        await asyncio.Future()  # run forever until cancelled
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
        default="ws://127.0.0.1:8000/ws/telemetry",
        help="WebSocket server URI (default: ws://127.0.0.1:8000/ws/telemetry)",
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

async def main_async(args: argparse.Namespace, stats: StreamStats) -> None:
    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.interval_ms <= 0:
        raise ValueError(f"--interval-ms must be > 0, got {args.interval_ms}")

    initial_profile = args.profile
    if args.record_id is not None:

        inverse = {rid: name for name, rid in PROFILE_RECORDS.items()}
        if args.record_id in inverse:
            initial_profile = inverse[args.record_id]
        else:
            raise ValueError(
                f"--record-id {args.record_id} is not one of "
                f"{sorted(PROFILE_RECORDS.values())}; "
                "dynamic control requires preloaded profiles 100/201/105"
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
                args.ws_url,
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
