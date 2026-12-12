# SQI audit conclusion

## What the code computes

There is no literal «формула 2.2» string in the repo. The live function is
`ai-dsp-service/app/dsp_pipeline.compute_sqi`: Welch power in 0.5–8 Hz over
total power, returning 0 when `max|x| >= 5`. It is called **after** the
0.5–8 Hz Butterworth in `ECGRingBuffer.get_window_result`, so on
band-limited windows the ratio is near 1 (SOAP mean ≈ 0.98).

Offline NPZ windows are ADC-scale; production streams are peak-normalized
(~1.5). Variant `(a) sqi_a_current` therefore applies the same peak-normalize
before `compute_sqi`. Literal ADC clip (`sqi_a_adc_clip`) zeros most windows
and is reported only as a scale artefact.

## Alignment

- Test reconstructed windows: 22942
- Median corr(zscore(filt), X): 1.000000
- Alignment OK (≥0.99): True
- Source: `alignment.json`

## Noise→Arrhythmia vs legacy 1088

- FINAL_CONFIG test Noise→Arrhythmia count: **382**
  (`summary.csv`, variant rows share this count)
- Legacy 1088 reproduced: **False**
- Of those 382, current SQI `< 0.45` covers **1** window (0.26%)
- Legacy figure used `dataset_test.npz` (n=32053) with 0.50/0.50 thresholds;
  this audit uses split_v2 test (n=29078) with τ_arr=0.10 / τ_noise=0.70

**Text fix required regardless of the new option:** the claim that 1088
Noise→Arrhythmia windows are cut by `SQI < 0.45` and `K = 2` is false on the
current protocol and must be removed.

## Test variant summary

| variant | roc_auc_noise_vs_rest | n_noise_to_arr_below_0_45 | frac_noise_to_arr_below_0_45 | mean_noise | mean_normal |
| --- | --- | --- | --- | --- | --- |
| sqi_a_current | 0.931142 | 1 | 0.0026178 | 0.766191 | 0.960678 |
| sqi_a_band_noclip | 0.931455 | 0 | 0 | 0.77271 | 0.961718 |
| sqi_a_adc_clip | 0.305672 | 373 | 0.97644 | 0.616645 | 0.359537 |
| sqi_b_raw | 0.30718 | 26 | 0.0680628 | 0.714902 | 0.554799 |
| sqi_c_qrs | 0.846544 | 288 | 0.753927 | 0.20501 | 0.355588 |
| sqi_c_ksqi | 0.898686 | -1 | nan | 1.35801 | 9.83789 |

Notes:

- `(a)` ranks Noise well (AUC≈0.93) but almost never falls below 0.45, so as a
  deployed barrier it matches «no barrier» in the alert ablation.
- `(b)` raw 0.5–8 Hz has AUC≪0.5 (Noise has *more* in-band power) — not usable.
- `(c)` QRS 5–15 Hz strongly cuts false alerts but missed the OOF AUC≥0.80 gate
  (OOF AUC 0.758).

## Streaming false Noise alerts (test, report only)

| barrier | k=1 | k=2 | k=3 |
| --- | ---: | ---: | ---: |
| none | 174 | 63 | 32 |
| sqi_a_current | 174 | 63 | 32 |
| sqi_b_raw | 169 | 62 | 32 |
| sqi_c_qrs | 36 | 14 | 6 |
| sqi_c_ksqi | 162 | 59 | 29 |

Source: `alerts.csv`. θ=0.70; non-mixture streams only.

## Decision (OOF only)

- Adopt new **optional** mode: **pre_filter_ksqi**
- OOF AUC Noise: **0.8461**; false Noise alerts K=2: **460** vs none/a **465**
- Test confirms a small reduction: **59** vs **63**
- Session 4 recommended SQI: **`pre_filter_ksqi`** (env `SQI_MODE=pre_filter_ksqi`)
- Default code path remains **`post_filter`** (unchanged behaviour)
- Practical gain of kSQI vs no barrier is small; it meets the pre-registered
  OOF rule, not a large clinical improvement
- Formula: `formula.md`; machine-readable: `decision.json`

## Artifacts

- `windows_test.parquet`, `windows_oof.parquet`
- `summary.csv`, `alerts.csv`, `alignment.json`, `sqi_by_class.png`
