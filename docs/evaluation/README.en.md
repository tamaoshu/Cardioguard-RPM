# Classifier and System Evaluation (Post-Review, December 2026)

**English** | [Українська](README.md)

A concise summary of the checks backing the numbers in the thesis report.
Machine-readable artifacts: [`final_config.json`](final_config.json) and [`ablation_table.csv`](ablation_table.csv). All other script outputs are written to `results_new/`, which is ignored by git.

## 1. Patient Leakage and `split_v2`

- In the legacy `ext_v3` split, two patient-group overlaps were found between train and test:
  - `119`: MIT-BIH 119 in train ↔ NSTDB `119e*` in test;
  - `201_202`: recordings 201 and 202 belong to the same patient.

  Therefore, the legacy Macro F1 of 0.8564 was evaluated on a leaky split. You can reproduce the audit with `audit_split.py`.
- AFDB lists 25 entries in `RECORDS`, but signals exist only for 23 recordings: `00735` and `03665` lack `.dat` files. Pacemaker recordings 102/104/107/217 are excluded.
- [`splits/split_v2.json`](../../splits/split_v2.json) moves 202 and NSTDB `119e*` into train. Split sizes:
  - train: **47,287** windows / 40 groups;
  - test: **29,078** windows / 26 groups;
  - zero group overlap.

  Because recording 202 was moved, this test set is no longer the classic AAMI DS2.
- Synthetic NSTDB `bw/em/ma` noise is split between train and test by non-overlapping time halves.
- Dataset builder: `prepare_extended_dataset.py`. OOF folds are grouped by `patient_group`: `train.py`, `train_cv.py`.

## 2. Protocol and Ablations

- Protocol:
  - 5-fold patient-group OOF, 20 epochs, seeds 42–46;
  - identical LR, scheduler, and sampler;
  - epoch and thresholds are selected strictly on OOF;
  - test inference runs only after selection is frozen.
- Scripts: `run_ablation.py` (training) and `analyze_ablation.py` (table, paired patient-bootstrap, 1,000 resamples of 26 groups).

| Configuration (test, 5 seeds) | Macro F1 | 95% CI (patients) | Macro AUC | Min recall |
|---|---|---|---|---|
| Baseline without EMA, argmax | 0.865 ± 0.017 | 0.804–0.914 | 0.963 | 0.837 |
| + EMA, thresholds 0.50/0.50 (old recipe) | 0.879 ± 0.006 | 0.820–0.925 | 0.965 | 0.837 |
| No attention, 0.50/0.50 | 0.882 ± 0.007 | 0.825–0.928 | 0.967 | 0.856 |
| No augmentation, 0.50/0.50 | 0.879 ± 0.008 | 0.819–0.927 | 0.966 | 0.848 |
| **FINAL_CONFIG**: no attention, OOF thresholds 0.10/0.70 | **0.872 ± 0.009** | 0.811–0.921 | 0.967 | 0.831 |

- No ablation yields a statistically significant Macro F1 difference: all paired CIs include zero. Conclusion: "difference within variance."
- `FINAL_CONFIG` recall: Normal / Arrhythmia / Noise = 0.831 / 0.949 / 0.870.
- Limitation: `FINAL_CONFIG` OOF min recall is 0.696, below the 0.80 floor; the criterion was not changed post hoc.

## 3. Deployed Model

- `ai-dsp-service/models/cardio_cnn_lstm.onnx` — **`B8`** (`no_attention`, `0.5–8 Hz` band, `split_v3_f8` dataset with fixed pre-filter noise mixing), seed `42`, epoch `6`. Parameters and SHA-256 are in [`final_config.json`](final_config.json) (`selected_before_test_evaluation: false`, because the production model swap was decided after reviewing `v3_f8` test results and the 1-second continuous-noise test).
- Decision parameters are stored in ONNX `metadata_props` (`tau_arrhythmia=0.5`, `tau_noise=0.5`, `f_high=8.0`). `inference_engine.py` reads them from there.
- The model has no attention layer, so ONNX exposes only the `logits` output, and the UI hides the attention strip.
- Export command (checkpoints are not stored in git):

  ```bash
  python evaluate_and_export.py --cpu --export-onnx --f-high 8.0 \
    --checkpoint results_new/band/B8/final/model_best.pt \
    --onnx ai-dsp-service/models/cardio_cnn_lstm.onnx \
    --test-npz data/processed/dataset_test_split_v3_f8.npz
  ```

- Post-export verification (`results_new/band/B8/candidate_export.json`):
  - PyTorch ↔ ONNX (CPU) parity: max abs diff `1.43·10⁻⁶`;
  - `v3_f8` test set: Macro F1 **`0.8461`**, recall Normal / Arrhythmia / Noise = `0.916 / 0.754 / 0.858` (5-seed mean `0.849 ± 0.006`).
- The previous model **`B-ref`** (epoch `10`, thresholds `0.10/0.70`, `split_v2`, Macro F1 `0.8724` on `v2` / `0.712 ± 0.011` on `v3_f8`) is archived at `ai-dsp-service/models/archive/cardio_cnn_lstm_bref_v2.onnx` and `docs/evaluation/archive/final_config_bref_v2.json`. Full report and rollback procedure: [`alarm_events_and_band.md`](alarm_events_and_band.md).

## 4. Signal Quality Index (SQI)

- `dsp_pipeline.compute_sqi` computes the Welch power fraction in `0.5–8 Hz`, but **after** the `0.5–8 Hz` filter. As a result, on real data SQI ≈ 1.
- On `split_v2` with thresholds `0.10/0.70`, the classifier misclassifies 382 Noise windows as Arrhythmia. Only one of them has SQI < 0.45. Thus, claiming that SQI filters out those errors is false.
- Under the OOF criterion (AUC ≥ 0.80 and fewer false alarms), only pre-filter kSQI passed. It is available as an option:
  - mode: `SQI_MODE=pre_filter_ksqi`;
  - threshold: `KSQI_THRESHOLD=1.9936`.

  `post_filter` remains the default because the practical gain is small. Analysis scripts: `analyze_sqi.py`, `sqi_analysis.py`.

## 5. Alerts

- Offline alert state-machine replay: `eval_alarms.py`. Grid: θ ∈ {0.5…0.8}, K ∈ {1, 2, 3}, SQI ∈ {none, kSQI}.
- **No operating point achieves episode sensitivity ≥ 0.90 on OOF.** The rule was not relaxed.
- Diagnostic point θ=0.5, K=1:
  - OOF: sensitivity 0.75;
  - test: sensitivity 0.90, 67 false alarms per hour of labeled windows (not a clinical rate).
- Detection latency in offline replay: median 10 s, p90 12 s. Offline windows step every 2 s, whereas the live service runs inference every second (`INFERENCE_STEP=100`).
- State-machine fixes in `AlertService`:
  - priority: UNRELIABLE → Noise-veto → NORMAL → PRE_ALERT → CRITICAL;
  - minimum patient θ is 0.35 (UI, service, SQL CHECK, OpenAPI);
  - default configuration after deploying `B8`: `θ = 0.50`, `K_live = 2` (see [`alarm_events_and_band.md`](alarm_events_and_band.md)).
- Alert grouping in the live service (no refractory period): repeated triggers within `60 s` of `last_triggered_at` merge into one event while preserving `acknowledged` (`AlertService` uses an injected server `Clock` with a `±60 s` clock-skew tolerance). After each trigger, counter K resets to zero.

## 6. Performance

- Single 10-s window inference on CPU (`scripts/bench_inference_latency.py`, 50 warmup, 200 runs, checkpoint and ONNX of the same model):

  | Runtime | Mean | Median | p95 | p99 | Max |
  |---|---|---|---|---|---|
  | PyTorch | 6.55 ms | 7.13 ms | 9.37 ms | 10.63 ms | 12.07 ms |
  | ONNX Runtime | 2.74 ms | 2.38 ms | 3.67 ms | 4.18 ms | 4.32 ms |

- Backpressure (`scripts/load_backpressure.py`, Drop-Oldest queue, `maxsize=200`), 60 Hz in / 20 Hz out, 20 s:
  - actual rates: 60.05 / 20.55 Hz;
  - dropped 600 of 1,201 frames;
  - queue wait p95: 3.34 s.
- Process memory (`scripts/perf_rss_memory.py`, 10 min): RSS 72.5–72.8 MiB with no growth. Message size: 1,928 B.
- k6, ~50 VUs (`scripts/parse_k6_summary.py`), p95:
  - `patients_list` 17.7 ms;
  - `patient_detail` 20.6 ms;
  - `patient_alerts` 69.4 ms;
  - `auth_login` 286 ms (BCrypt-12).

  SOAP generation takes 97–173 s and runs asynchronously.
- `PEAK_DISTANCE=33` bounds RR ≥ 330 ms, i.e., HR ≲ 182 bpm. The classifier does not rely on HR.

## 7. Security and Deployment

- Default `docker compose` exposes only port 80 (Nginx). Development ports live in `docker-compose.dev.yml`.
- Ingest `/ws/telemetry/{token}` requires HMAC `exp`+`sig` (`TELEMETRY_WS_SECRET`).
- STOMP `/ws` requires JWT.
- Accessing another doctor's SOAP/PDF returns 403 (`loadOwned` check).
- Test-bench limitations:
  - no TLS on 443 or in JDBC;
  - the pgcrypto key is passed as a bind parameter and may appear in DBMS logs.
- `core-service` runs on Spring Boot 4.1.3. `mvn -f core-service verify` (JDK 21) passes: 151 tests, JaCoCo LINE 97.58%, BRANCH 87.62% (gate ≥ 80%).
- `ai-dsp-service`: 63 pytest tests, coverage 86.04% (gate ≥ 80%).
- Repository-wide tests (`pytest tests`): 38 passed.
