# Inference latency microbenchmark (Session 5)

Warmup=50, runs=200, device=cpu.

backend     n  mean_ms  median_ms    p95_ms    p99_ms  min_ms  max_ms   std_ms  max_vs_mean_plus_1_6_sigma  min_vs_mean_minus_1_7_sigma  looks_narrow_symmetric
pytorch 200.0 8.213681    7.81290 12.277025 13.586702  3.5830 14.3810 2.175956                    2.685790                    -0.931556                   False
   onnx 200.0 3.199641    3.67345  3.964665  4.178273  1.7944  6.9579 0.824061                    2.439762                    -0.004337                   False

## Environment

```json
{
  "os": "Windows-11-10.0.26200-SP0",
  "python": "3.14.4",
  "torch": "2.11.0+cu128",
  "onnxruntime": "1.30.0",
  "device": "cpu",
  "torch_num_threads": 24,
  "omp_num_threads": null,
  "cpu_affinity": "[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]",
  "checkpoint": "C:\\Users\\yozor\\Desktop\\history\\diploma\\results_new\\ablation\\final\\model_best.pt",
  "onnx": "C:\\Users\\yozor\\Desktop\\history\\diploma\\models\\cardio_cnn_lstm.onnx",
  "npz": "C:\\Users\\yozor\\Desktop\\history\\diploma\\data\\processed\\dataset_test_split_v2.npz",
  "warmup": 50,
  "runs": 200,
  "n_windows": 500
}
```

## Narrow-spread check

Hypothesis: max ≈ mean+1.6σ and min ≈ mean−1.7σ (suspiciously tight).
See `looks_narrow_symmetric` column. Process CPU affinity on Windows noted in env;
hard pinning is limited — documented, not forced.
