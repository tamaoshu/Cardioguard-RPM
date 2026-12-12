# Backpressure 60 Hz produce / 20 Hz consume (20 s)

Absolute-rate pacing (`next_t = t0 + n/hz`). Queue: ``BackpressureQueue`` Drop-Oldest,
``maxsize=200``.

| Metric | Value |
|--------|------:|
| Produced | 1201 |
| Consumed | 411 |
| Dropped | 600 |
| Drop rate | 49.96% |
| Nominal producer Hz | 60.0 |
| Effective producer Hz | 60.050 |
| Nominal consumer Hz | 20.0 |
| Effective consumer Hz | 20.550 |
| Latency p50 (ms) | 3328.53 |
| Latency p95 (ms) | 3342.50 |
| Latency p99 (ms) | 3541.04 |
| Latency mean (ms) | 2925.53 |
| Producer lag events | 0 |
| Consumer lag events | 0 |
| Duration requested (s) | 20.0 |

![](backpressure_60_20.png)
