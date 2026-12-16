from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-dsp-service"))

from app.kafka_io import BackpressureQueue

FIGURE_DPI = 150
PERF_DIR = ROOT / "results_new" / "perf"


async def _sleep_until(deadline: float) -> None:
    delay = deadline - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)


async def _run_load(
    *,
    maxsize: int,
    producer_hz_fn: Callable[[float], float],
    consumer_hz: float,
    duration_s: float,
    nominal_producer_hz: float,
) -> dict[str, Any]:
    queue = BackpressureQueue(maxsize=maxsize)
    latencies_ms: list[float] = []
    depth_series: list[tuple[float, int, int]] = []
    produced = 0
    consumed = 0
    producer_lag_events = 0
    consumer_lag_events = 0
    t0 = time.perf_counter()

    async def producer() -> None:
        nonlocal produced, producer_lag_events
        seq = 0
        next_t = t0
        while True:
            now = time.perf_counter()
            elapsed = now - t0
            if elapsed >= duration_s:
                break
            hz = float(producer_hz_fn(elapsed))
            if hz <= 0:
                await asyncio.sleep(0.01)
                continue
            interval = 1.0 / hz
            if now > next_t + interval:
                producer_lag_events += 1
                next_t = now
            await _sleep_until(next_t)
            enqueue_t = time.perf_counter()
            await queue.put({"seq": seq, "t": enqueue_t})
            produced += 1
            seq += 1
            elapsed_after = enqueue_t - t0
            depth_series.append(
                (elapsed_after, queue.qsize, queue.dropped_frames_total)
            )
            next_t += interval

    async def consumer() -> None:
        nonlocal consumed, consumer_lag_events
        interval = 1.0 / consumer_hz
        next_t = t0
        while True:
            now = time.perf_counter()
            if now - t0 >= duration_s + 0.5:
                break
            if now > next_t + interval:
                consumer_lag_events += 1
                next_t = now
            await _sleep_until(next_t)
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.2)
            except TimeoutError:
                if time.perf_counter() - t0 >= duration_s:
                    break
                next_t = time.perf_counter() + interval
                continue
            latency = (time.perf_counter() - float(item["t"])) * 1000.0
            latencies_ms.append(latency)
            consumed += 1
            queue.task_done()
            next_t += interval

    await asyncio.gather(producer(), consumer())
    wall = time.perf_counter() - t0
    lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.asarray([0.0])

    return {
        "produced": produced,
        "consumed": consumed,
        "dropped": queue.dropped_frames_total,
        "maxsize": maxsize,
        "nominal_producer_hz": nominal_producer_hz,
        "consumer_hz_nominal": consumer_hz,
        "duration_s_requested": duration_s,
        "duration_s_wall": wall,
        "effective_producer_hz": produced / duration_s if duration_s > 0 else 0.0,
        "effective_consumer_hz": consumed / duration_s if duration_s > 0 else 0.0,
        "producer_lag_events": producer_lag_events,
        "consumer_lag_events": consumer_lag_events,
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "latency_p99_ms": float(np.percentile(lat, 99)),
        "latency_mean_ms": float(statistics.fmean(latencies_ms)) if latencies_ms else 0.0,
        "depth_series": depth_series,
        "latencies_ms": latencies_ms,
    }


def _write_timeseries_csv(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t_s", "queue_depth", "dropped_cum", "latency_ms"])
        lats = result["latencies_ms"]
        depth = result["depth_series"]
        n = max(len(depth), len(lats))
        for i in range(n):
            t_s = depth[i][0] if i < len(depth) else ""
            q = depth[i][1] if i < len(depth) else ""
            d = depth[i][2] if i < len(depth) else ""
            lat = lats[i] if i < len(lats) else ""
            writer.writerow([t_s, q, d, lat])


def _write_figure(result: dict[str, Any], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    depth = result["depth_series"]
    t_depth = [p[0] for p in depth]
    q_depth = [p[1] for p in depth]
    n_drop = [p[2] for p in depth]
    lats = result["latencies_ms"]

    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.2), sharex=True)
    axes[0].plot(t_depth, q_depth, color="#222222", linewidth=1.0)
    axes[0].axhline(result["maxsize"], color="#888888", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Queue depth")
    axes[0].set_title(title)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_depth, n_drop, color="#222222", linewidth=1.0)
    axes[1].set_ylabel("Dropped frames (cum.)")
    axes[1].grid(True, alpha=0.3)

    if lats:
        t_lat = np.linspace(0, result["duration_s_requested"], num=len(lats))
        axes[2].plot(t_lat, lats, color="#222222", linewidth=0.7, alpha=0.85)
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)


def _write_markdown(result: dict[str, Any], out_path: Path, figure_name: str, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drop_rate = (
        100.0 * result["dropped"] / result["produced"] if result["produced"] else 0.0
    )
    text = f"""# {title}

Absolute-rate pacing (`next_t = t0 + n/hz`). Queue: ``BackpressureQueue`` Drop-Oldest,
``maxsize={result['maxsize']}``.

| Metric | Value |
|--------|------:|
| Produced | {result['produced']} |
| Consumed | {result['consumed']} |
| Dropped | {result['dropped']} |
| Drop rate | {drop_rate:.2f}% |
| Nominal producer Hz | {result['nominal_producer_hz']} |
| Effective producer Hz | {result['effective_producer_hz']:.3f} |
| Nominal consumer Hz | {result['consumer_hz_nominal']} |
| Effective consumer Hz | {result['effective_consumer_hz']:.3f} |
| Latency p50 (ms) | {result['latency_p50_ms']:.2f} |
| Latency p95 (ms) | {result['latency_p95_ms']:.2f} |
| Latency p99 (ms) | {result['latency_p99_ms']:.2f} |
| Latency mean (ms) | {result['latency_mean_ms']:.2f} |
| Producer lag events | {result['producer_lag_events']} |
| Consumer lag events | {result['consumer_lag_events']} |
| Duration requested (s) | {result['duration_s_requested']} |

![]({figure_name})
"""
    out_path.write_text(text, encoding="utf-8")


def _serializable(result: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in result.items() if k not in {"depth_series", "latencies_ms"}}
    out["n_latency_samples"] = len(result["latencies_ms"])
    out["n_depth_samples"] = len(result["depth_series"])
    return out


def run_scenario(
    *,
    name: str,
    maxsize: int,
    consumer_hz: float,
    duration_s: float,
    producer_hz_fn: Callable[[float], float],
    nominal_producer_hz: float,
    title: str,
    out_dir: Path = PERF_DIR,
) -> dict[str, Any]:
    result = asyncio.run(
        _run_load(
            maxsize=maxsize,
            producer_hz_fn=producer_hz_fn,
            consumer_hz=consumer_hz,
            duration_s=duration_s,
            nominal_producer_hz=nominal_producer_hz,
        )
    )
    out = out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(
        json.dumps(_serializable(result), indent=2), encoding="utf-8"
    )
    _write_timeseries_csv(result, out / f"{name}.csv")
    _write_figure(result, out / f"{name}.png", title)
    _write_markdown(result, out / f"{name}.md", f"{name}.png", title)
    print(
        f"{name}: produced={result['produced']} consumed={result['consumed']} "
        f"dropped={result['dropped']} "
        f"eff_prod={result['effective_producer_hz']:.2f}Hz "
        f"eff_cons={result['effective_consumer_hz']:.2f}Hz "
        f"p95={result['latency_p95_ms']:.1f}ms"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        choices=("60_20", "ramp_10_30", "both"),
        default="both",
    )
    parser.add_argument("--maxsize", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=PERF_DIR)
    args = parser.parse_args()

    if args.scenario in ("60_20", "both"):
        run_scenario(
            name="backpressure_60_20",
            maxsize=args.maxsize,
            consumer_hz=20.0,
            duration_s=20.0,
            producer_hz_fn=lambda _t: 60.0,
            nominal_producer_hz=60.0,
            title="Backpressure 60 Hz produce / 20 Hz consume (20 s)",
            out_dir=args.out_dir,
        )

    if args.scenario in ("ramp_10_30", "both"):
        # Fig 3.10 style: producer steps 10 → 30 Hz at midpoint; consumer 10 Hz.
        def ramp(t: float) -> float:
            return 10.0 if t < 15.0 else 30.0

        run_scenario(
            name="backpressure_ramp_10_30",
            maxsize=args.maxsize,
            consumer_hz=10.0,
            duration_s=30.0,
            producer_hz_fn=ramp,
            nominal_producer_hz=20.0,  # average of 10 then 30
            title="Backpressure ramp producer 10→30 Hz / consumer 10 Hz (30 s)",
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
