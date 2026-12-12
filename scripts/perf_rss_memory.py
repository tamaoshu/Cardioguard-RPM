"""RSS memory over continuous BackpressureQueue processing (Session 5)."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-dsp-service"))

from app.kafka_io import BackpressureQueue

PERF_DIR = ROOT / "results_new" / "perf"

SAMPLE_MESSAGE = {
    "telemetry_token": "9b1deb4d-3b7d-4bad-9bdd-2b0d7b3dcb6d",
    "timestamp_ms": 1_700_000_000_000,
    "waveform": {
        "filtered": [0.01 * i for i in range(100)],
        "raw": [0.02 * i for i in range(100)],
    },
    "analysis": {
        "window_ready": True,
        "hr_bpm": 72.0,
        "sdnn_ms": 40.0,
        "rmssd_ms": 28.0,
        "sqi": 0.95,
        "predicted_class": "NORMAL",
        "probabilities": {"NORMAL": 0.8, "ARRHYTHMIA": 0.1, "NOISE": 0.1},
        "ground_truth": "NORMAL",
        "is_match": True,
        "inference_latency_ms": 12.5,
        "alert_blocked": False,
        "attention_weights": None,
    },
    "source": "synthetic",
}


async def _run(*, duration_s: float, producer_hz: float, consumer_hz: float, maxsize: int) -> dict:
    queue = BackpressureQueue(maxsize=maxsize)
    proc = psutil.Process()
    rss_rows: list[tuple[float, int]] = []
    produced = 0
    consumed = 0
    t0 = time.perf_counter()
    message_bytes = len(json.dumps(SAMPLE_MESSAGE).encode("utf-8"))

    async def producer() -> None:
        nonlocal produced
        next_t = t0
        interval = 1.0 / producer_hz
        seq = 0
        while time.perf_counter() - t0 < duration_s:
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            payload = dict(SAMPLE_MESSAGE)
            payload["timestamp_ms"] = int(time.time() * 1000)
            payload["seq"] = seq
            # Force serialize cost similar to Kafka path.
            _ = json.dumps(payload).encode("utf-8")
            await queue.put(payload)
            produced += 1
            seq += 1
            next_t += interval

    async def consumer() -> None:
        nonlocal consumed
        next_t = t0
        interval = 1.0 / consumer_hz
        while time.perf_counter() - t0 < duration_s + 0.5:
            delay = next_t - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.2)
            except TimeoutError:
                if time.perf_counter() - t0 >= duration_s:
                    break
                next_t = time.perf_counter() + interval
                continue
            _ = json.dumps(item).encode("utf-8")
            consumed += 1
            queue.task_done()
            next_t += interval

    async def sampler() -> None:
        while time.perf_counter() - t0 < duration_s:
            rss_rows.append((time.perf_counter() - t0, int(proc.memory_info().rss)))
            await asyncio.sleep(1.0)
        rss_rows.append((time.perf_counter() - t0, int(proc.memory_info().rss)))

    await asyncio.gather(producer(), consumer(), sampler())
    return {
        "duration_s": duration_s,
        "produced": produced,
        "consumed": consumed,
        "dropped": queue.dropped_frames_total,
        "message_size_bytes": message_bytes,
        "rss_rows": rss_rows,
        "rss_min_bytes": min(r[1] for r in rss_rows),
        "rss_max_bytes": max(r[1] for r in rss_rows),
        "rss_last_bytes": rss_rows[-1][1],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--producer-hz", type=float, default=30.0)
    parser.add_argument("--consumer-hz", type=float, default=20.0)
    parser.add_argument("--maxsize", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=PERF_DIR)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    print(f"Starting RSS run for {args.duration_s:.0f}s...", flush=True)
    result = asyncio.run(
        _run(
            duration_s=args.duration_s,
            producer_hz=args.producer_hz,
            consumer_hz=args.consumer_hz,
            maxsize=args.maxsize,
        )
    )

    csv_path = out / "rss_over_time.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "rss_bytes"])
        for t, rss in result["rss_rows"]:
            w.writerow([f"{t:.3f}", rss])

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ts = [r[0] for r in result["rss_rows"]]
    rss_mib = [r[1] / (1024 * 1024) for r in result["rss_rows"]]
    ax.plot(ts, rss_mib, color="#222222", linewidth=1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RSS (MiB)")
    ax.set_title("Process RSS during continuous queue processing")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "rss_over_time.png", dpi=140)
    plt.close(fig)

    meta = {
        "duration_s": result["duration_s"],
        "produced": result["produced"],
        "consumed": result["consumed"],
        "dropped": result["dropped"],
        "message_size_bytes": result["message_size_bytes"],
        "rss_min_bytes": result["rss_min_bytes"],
        "rss_max_bytes": result["rss_max_bytes"],
        "rss_last_bytes": result["rss_last_bytes"],
        "rss_min_mib": result["rss_min_bytes"] / (1024 * 1024),
        "rss_max_mib": result["rss_max_bytes"] / (1024 * 1024),
        "n_samples": len(result["rss_rows"]),
    }
    (out / "message_size_bytes.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
