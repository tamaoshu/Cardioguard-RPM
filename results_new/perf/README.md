# Session 5 — performance artifacts

All numbers come from the CSV/JSON beside this file (no invented values).

## Queue stress

| Scenario | Artifacts | Notes |
|----------|-----------|-------|
| 60 Hz produce / 20 Hz consume, 20 s | `backpressure_60_20.{json,csv,md,png}` | Absolute-rate pacing; effective ≈60.05 / 20.55 Hz |
| Ramp 10→30 Hz produce / 10 Hz consume, 30 s | `backpressure_ramp_10_30.*` | Mid-run step; overall effective ≈19.97 / 10.20 Hz |

Script: `scripts/load_backpressure.py`.

## RSS (≥10 min)

- `rss_over_time.csv` / `rss_over_time.png` — ~601 s, ~597 samples
- `message_size_bytes.json` — JSON size **1928 B**; RSS ≈ **72.5–72.8 MiB**

Script: `scripts/perf_rss_memory.py`.

## Inference latency (табл. 3.4)

- Raw: `latency_pytorch_raw.csv`, `latency_onnx_raw.csv` (n=200 after warmup=50)
- Summary: `latency_summary.csv` / `.md`, env: `latency_env.json`
- Narrow-spread hypothesis (`max≈mean+1.6σ`, `min≈mean−1.7σ`): **False** for both backends

Script: `scripts/bench_inference_latency.py`.

## k6 (табл. 3.5)

Summaries from `--summary-export`:

- `k6_doctor_api_summary.json`
- `k6_soap_report_summary.json`
- `k6_auth_login_summary.json` (BCrypt login isolation)
- Parsed: `k6_latency_by_endpoint.csv`, `k6_table.md`

NFR2 (doctor p95 < 1000 ms @ ~50 VU): **PASS** (`patients_list` p95≈18 ms; `auth_login` p95≈286 ms).
SOAP create has its own longer budget (~360 s); report separately — p95 of `soap_report_duration_ms` ≈169 s under that budget.

Parser: `scripts/parse_k6_summary.py`.

## RR cap note

- `rr_cap_note.md` / `.json` — PEAK_DISTANCE=33 → RR≥330 ms / HR≲182; ~34.4% of test windows have unconstrained HR>182. Classifier inputs unchanged.
