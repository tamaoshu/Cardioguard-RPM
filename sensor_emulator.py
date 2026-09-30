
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

PROFILE_RECORDS: Final[dict[str, int]] = {
    "normal": 100,
    "arrhythmia": 201,
    "noise": 105,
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

def resolve_record_id(profile: str, record_id: int | None) -> int:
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
    return signal_rs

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

async def stream_dry_run(
    signal: np.ndarray,
    record_id: int,
    *,
    batch_size: int,
    interval_ms: float,
    loop: bool,
    stats: StreamStats,
    max_packets: int | None = None,
) -> None:
    interval_sec = interval_ms / 1000.0
    next_deadline = time.perf_counter()
    prev_send = next_deadline
    cursor = 0
    packet_idx = 0

    logger.info(
        "Dry-run streaming record %d | batch=%d interval=%.1f ms loop=%s",
        record_id,
        batch_size,
        interval_ms,
        loop,
    )

    for cursor, batch in iter_batches(
        signal, batch_size, loop=loop, start_index=cursor
    ):
        now = await _pace_until(next_deadline)
        actual_interval_ms = (now - prev_send) * 1000.0
        jitter_ms = actual_interval_ms - interval_ms
        prev_send = now
        next_deadline += interval_sec

        payload = build_payload(record_id, batch)
        stats.record_packet(batch.size)
        packet_idx += 1

        logger.info(
            "packet=%d shape=%s first=%.1f last=%.1f "
            "interval_ms=%.2f jitter_ms=%+.2f cursor=%d",
            packet_idx,
            batch.shape,
            float(batch[0]),
            float(batch[-1]),
            actual_interval_ms,
            jitter_ms,
            cursor,
        )

        if packet_idx == 1 or packet_idx % 50 == 0:
            logger.debug("payload=%s", json.dumps(payload))

        if max_packets is not None and packet_idx >= max_packets:
            break

async def stream_websocket(
    url: str,
    signal: np.ndarray,
    record_id: int,
    *,
    batch_size: int,
    interval_ms: float,
    loop: bool,
    stats: StreamStats,
) -> None:
    try:
        import websockets
        from websockets.exceptions import ConnectionClosed
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise SystemExit(
            "Missing dependency 'websockets'. Install with: pip install websockets"
        ) from exc

    interval_sec = interval_ms / 1000.0
    cursor = 0
    exhausted = False

    logger.info(
        "WebSocket streaming record %d -> %s | batch=%d interval=%.1f ms loop=%s",
        record_id,
        url,
        batch_size,
        interval_ms,
        loop,
    )

    while not exhausted:
        try:
            logger.info("Connecting to %s ...", url)
            async with websockets.connect(url) as ws:
                logger.info("Connected to %s", url)
                next_deadline = time.perf_counter()
                batch_iter = iter_batches(
                    signal, batch_size, loop=loop, start_index=cursor
                )
                while True:
                    try:
                        cursor, batch = next(batch_iter)
                    except StopIteration:
                        exhausted = True
                        logger.info("Recording finished (loop disabled)")
                        break

                    await _pace_until(next_deadline)
                    next_deadline += interval_sec

                    payload = build_payload(record_id, batch)
                    await ws.send(json.dumps(payload))
                    stats.record_packet(batch.size)

                    if stats.packets_sent == 1 or stats.packets_sent % 100 == 0:
                        logger.info(
                            "sent packets=%d samples=%d cursor=%d",
                            stats.packets_sent,
                            stats.samples_sent,
                            cursor,
                        )
        except asyncio.CancelledError:
            raise
        except (ConnectionClosed, OSError, TimeoutError) as exc:
            logger.warning(
                "WebSocket unavailable (%s). Retrying in %.1f s ...",
                exc,
                RECONNECT_SEC,
            )
            await asyncio.sleep(RECONNECT_SEC)
        except Exception as exc:  # noqa: BLE001 - keep emulator alive
            logger.warning(
                "Unexpected WebSocket error (%s: %s). Retrying in %.1f s ...",
                type(exc).__name__,
                exc,
                RECONNECT_SEC,
            )
            await asyncio.sleep(RECONNECT_SEC)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Emulate an edge wearable streaming raw ECG telemetry over WebSocket."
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
        help="Explicit MIT-BIH record ID (overrides --profile)",
    )
    parser.add_argument(
        "--profile",
        type=str,
        choices=sorted(PROFILE_RECORDS.keys()),
        default="normal",
        help="Patient profile preset (default: normal -> record 100)",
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
        help="Stop when the recording ends",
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
    record_id = resolve_record_id(args.profile, args.record_id)
    signal = load_raw_telemetry(args.raw_dir, record_id)

    if args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.interval_ms <= 0:
        raise ValueError(f"--interval-ms must be > 0, got {args.interval_ms}")

    try:
        if args.dry_run:
            await stream_dry_run(
                signal,
                record_id,
                batch_size=args.batch_size,
                interval_ms=args.interval_ms,
                loop=args.loop,
                stats=stats,
                max_packets=args.max_packets,
            )
        else:
            await stream_websocket(
                args.ws_url,
                signal,
                record_id,
                batch_size=args.batch_size,
                interval_ms=args.interval_ms,
                loop=args.loop,
                stats=stats,
            )
    except asyncio.CancelledError:
        logger.info("Streaming cancelled")
        raise
    finally:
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
