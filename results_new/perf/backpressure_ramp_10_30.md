# Backpressure ramp producer 10→30 Hz / consumer 10 Hz (30 s)

Absolute-rate pacing (`next_t = t0 + n/hz`). Queue: ``BackpressureQueue`` Drop-Oldest,
``maxsize=200``.

| Metric | Value |
|--------|------:|
| Produced | 599 |
| Consumed | 306 |
| Dropped | 98 |
| Drop rate | 16.36% |
| Nominal producer Hz | 20.0 |
| Effective producer Hz | 19.967 |
| Nominal consumer Hz | 10.0 |
| Effective consumer Hz | 10.200 |
| Latency p50 (ms) | 100.92 |
| Latency p95 (ms) | 6670.83 |
| Latency p99 (ms) | 6794.26 |
| Latency mean (ms) | 2279.39 |
| Producer lag events | 0 |
| Consumer lag events | 0 |
| Duration requested (s) | 30.0 |

![](backpressure_ramp_10_30.png)
