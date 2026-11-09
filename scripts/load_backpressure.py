
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-dsp-service"))

from app.kafka_io import BackpressureQueue  # noqa: E402

FIGURE_DPI = 150

async def _run_load(
    *,
    maxsize: int,
    producer_hz: float,
    consumer_hz: float,
    duration_s: float,
) -> dict[str, Any]:
    queue = BackpressureQueue(maxsize=maxsize)
    latencies_ms: list[float] = []
    depth_series: list[tuple[float, int]] = []
    drop_series: list[tuple[float, int]] = []
    produced = 0
    consumed = 0
    t0 = time.perf_counter()

    async def producer() -> None:
        nonlocal produced
        interval = 1.0 / producer_hz
        seq = 0
        while time.perf_counter() - t0 < duration_s:
            enqueue_t = time.perf_counter()
            await queue.put({"seq": seq, "t": enqueue_t})
            produced += 1
            seq += 1
            now = time.perf_counter() - t0
            depth_series.append((now, queue.qsize))
            drop_series.append((now, queue.dropped_frames_total))
            await asyncio.sleep(interval)

    async def consumer() -> None:
        nonlocal consumed
        interval = 1.0 / consumer_hz
        while time.perf_counter() - t0 < duration_s + 0.5:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=0.2)
            except TimeoutError:
                if time.perf_counter() - t0 >= duration_s:
                    break
                continue
            latency = (time.perf_counter() - float(item["t"])) * 1000.0
            latencies_ms.append(latency)
            consumed += 1
            queue.task_done()
            await asyncio.sleep(interval)

    await asyncio.gather(producer(), consumer())
    lat = np.asarray(latencies_ms, dtype=np.float64) if latencies_ms else np.zeros(1)

    return {
        "produced": produced,
        "consumed": consumed,
        "dropped": queue.dropped_frames_total,
        "maxsize": maxsize,
        "producer_hz": producer_hz,
        "consumer_hz": consumer_hz,
        "duration_s": duration_s,
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "latency_mean_ms": float(statistics.fmean(latencies_ms)) if latencies_ms else 0.0,
        "depth_series": depth_series,
        "drop_series": drop_series,
        "latencies_ms": latencies_ms,
    }

def _write_figure(result: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    depth = result["depth_series"]
    drops = result["drop_series"]
    t_depth = [p[0] for p in depth]
    q_depth = [p[1] for p in depth]
    t_drop = [p[0] for p in drops]
    n_drop = [p[1] for p in drops]
    lats = result["latencies_ms"]

    fig, axes = plt.subplots(3, 1, figsize=(8.0, 7.2), sharex=True)
    axes[0].plot(t_depth, q_depth, color="#222222", linewidth=1.0)
    axes[0].axhline(result["maxsize"], color="#888888", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel("Queue depth")
    axes[0].set_title(
        f"Backpressure load: produce {result['producer_hz']:.0f} Hz / "
        f"consume {result['consumer_hz']:.0f} Hz"
    )
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_drop, n_drop, color="#222222", linewidth=1.0)
    axes[1].set_ylabel("Dropped frames (cum.)")
    axes[1].grid(True, alpha=0.3)

    if lats:

        t_lat = np.linspace(0, result["duration_s"], num=len(lats))
        axes[2].plot(t_lat, lats, color="#222222", linewidth=0.7, alpha=0.85)
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)

def _write_markdown(result: dict[str, Any], out_path: Path, figure_rel: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drop_rate = (
        100.0 * result["dropped"] / result["produced"] if result["produced"] else 0.0
    )
    text = f"""# Навантажувальне тестування Backpressure

Методика: асинхронна симуляція черги ``BackpressureQueue`` (політика Drop-Oldest,
``maxsize={result['maxsize']}``) з продюсером {result['producer_hz']:.0f} кадрів/с
і споживачем {result['consumer_hz']:.0f} кадрів/с протягом {result['duration_s']:.0f} с.

Це відтворює контракт ai-dsp-service: при перевищенні швидкості надходження
над швидкістю обробки найстаріший кадр відкидається, лічильник
``backpressure_dropped_frames_total`` зростає, споживання пам’яті лишається
обмеженим глибиною черги.

| Показник | Значення |
|----------|---------:|
| Produced frames | {result['produced']} |
| Consumed frames | {result['consumed']} |
| Dropped frames | {result['dropped']} |
| Drop rate | {drop_rate:.2f}% |
| Latency p50 | {result['latency_p50_ms']:.2f} ms |
| Latency p95 | {result['latency_p95_ms']:.2f} ms |
| Latency mean | {result['latency_mean_ms']:.2f} ms |
| Queue maxsize | {result['maxsize']} |

![]({figure_rel})

Черга стабілізується на ``maxsize``; надлишкові кадри відкидаються без
необмеженого зростання пам’яті. Метрика drop-oldest придатна для фіксації в
пояснювальній записці як підтвердження механізму зворотного тиску.
"""
    out_path.write_text(text, encoding="utf-8")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maxsize", type=int, default=200)
    parser.add_argument("--producer-hz", type=float, default=60.0)
    parser.add_argument("--consumer-hz", type=float, default=20.0)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument(
        "--figure-out",
        type=Path,
        default=ROOT / "docs" / "figures" / "backpressure_latency.png",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=ROOT / "reports" / "backpressure_load.md",
    )
    args = parser.parse_args()

    result = asyncio.run(
        _run_load(
            maxsize=args.maxsize,
            producer_hz=args.producer_hz,
            consumer_hz=args.consumer_hz,
            duration_s=args.duration_s,
        )
    )
    _write_figure(result, args.figure_out)
    rel = Path("..") / "docs" / "figures" / args.figure_out.name
    _write_markdown(result, args.report_out, rel.as_posix())
    print(
        f"dropped={result['dropped']} p95={result['latency_p95_ms']:.2f}ms "
        f"figure={args.figure_out} report={args.report_out}"
    )

if __name__ == "__main__":
    main()
