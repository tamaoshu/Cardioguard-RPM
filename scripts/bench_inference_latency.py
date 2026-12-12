"""Inference latency microbenchmark PyTorch vs ONNX (Session 5 / table 3.4)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_and_export import load_checkpoint

PERF_DIR = ROOT / "results_new" / "perf"
DEFAULT_CKPT = ROOT / "results_new" / "ablation" / "final" / "model_best.pt"
DEFAULT_ONNX = ROOT / "models" / "cardio_cnn_lstm.onnx"
DEFAULT_NPZ = ROOT / "data" / "processed" / "dataset_test_split_v2.npz"


def _stats(arr: np.ndarray) -> dict[str, float]:
    return {
        "n": float(arr.size),
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def _narrow_spread_check(stats: dict[str, float]) -> dict[str, float | bool]:
    mean = stats["mean_ms"]
    std = stats["std_ms"]
    max_exp = mean + 1.6 * std
    min_exp = mean - 1.7 * std
    return {
        "max_vs_mean_plus_1_6_sigma": stats["max_ms"] - max_exp,
        "min_vs_mean_minus_1_7_sigma": stats["min_ms"] - min_exp,
        "looks_narrow_symmetric": bool(
            abs(stats["max_ms"] - max_exp) < 0.25 * max(std, 1e-6)
            and abs(stats["min_ms"] - min_exp) < 0.25 * max(std, 1e-6)
        ),
    }


def bench_pytorch(
    windows: np.ndarray,
    ckpt: Path,
    *,
    warmup: int,
    runs: int,
    device: torch.device,
) -> np.ndarray:
    model, _, _ = load_checkpoint(ckpt, device)
    model.eval()
    n = windows.shape[0]
    with torch.no_grad():
        for i in range(warmup):
            x = torch.from_numpy(windows[i % n]).unsqueeze(0).unsqueeze(0).to(device)
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat: list[float] = []
        for i in range(runs):
            x = torch.from_numpy(windows[i % n]).unsqueeze(0).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat.append((time.perf_counter() - t0) * 1000.0)
    return np.asarray(lat, dtype=np.float64)


def bench_onnx(windows: np.ndarray, onnx_path: Path, *, warmup: int, runs: int) -> np.ndarray:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    n = windows.shape[0]
    for i in range(warmup):
        x = windows[i % n].astype(np.float32, copy=False).reshape(1, 1, -1)
        _ = sess.run(None, {name: x})
    lat: list[float] = []
    for i in range(runs):
        x = windows[i % n].astype(np.float32, copy=False).reshape(1, 1, -1)
        t0 = time.perf_counter()
        _ = sess.run(None, {name: x})
        lat.append((time.perf_counter() - t0) * 1000.0)
    return np.asarray(lat, dtype=np.float64)


def _write_raw(path: Path, arr: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "latency_ms"])
        for i, v in enumerate(arr):
            w.writerow([i, f"{v:.6f}"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    p.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--out-dir", type=Path, default=PERF_DIR)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    with np.load(args.npz, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
    windows = X[: min(500, X.shape[0])]

    device = torch.device(args.device)
    # Best-effort affinity note on Windows.
    affinity_note = "not_set"
    try:
        import psutil

        proc = psutil.Process()
        aff = proc.cpu_affinity()
        affinity_note = str(aff)
    except Exception as exc:  # noqa: BLE001
        affinity_note = f"unavailable:{exc}"

    env = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "device": str(device),
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "cpu_affinity": affinity_note,
        "checkpoint": str(args.checkpoint),
        "onnx": str(args.onnx),
        "npz": str(args.npz),
        "warmup": args.warmup,
        "runs": args.runs,
        "n_windows": int(windows.shape[0]),
    }

    print("Benchmarking PyTorch...", flush=True)
    pt = bench_pytorch(windows, args.checkpoint, warmup=args.warmup, runs=args.runs, device=device)
    print("Benchmarking ONNX...", flush=True)
    ox = bench_onnx(windows, args.onnx, warmup=args.warmup, runs=args.runs)

    _write_raw(out / "latency_pytorch_raw.csv", pt)
    _write_raw(out / "latency_onnx_raw.csv", ox)

    rows = []
    for backend, arr in (("pytorch", pt), ("onnx", ox)):
        st = _stats(arr)
        narrow = _narrow_spread_check(st)
        rows.append({"backend": backend, **st, **narrow})

    # If narrow, re-run pytorch with longer warmup once and append.
    if rows[0]["looks_narrow_symmetric"]:
        print("Narrow symmetric spread detected; re-running PyTorch with warmup=200", flush=True)
        pt2 = bench_pytorch(
            windows, args.checkpoint, warmup=200, runs=args.runs, device=device
        )
        _write_raw(out / "latency_pytorch_raw_rewarm.csv", pt2)
        st2 = _stats(pt2)
        narrow2 = _narrow_spread_check(st2)
        rows.append({"backend": "pytorch_rewarm200", **st2, **narrow2})

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "latency_summary.csv", index=False)
    (out / "latency_env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    lines = [
        "# Inference latency microbenchmark (Session 5)",
        "",
        f"Warmup={args.warmup}, runs={args.runs}, device={device}.",
        "",
        summary.to_string(index=False),
        "",
        "## Environment",
        "",
        "```json",
        json.dumps(env, indent=2),
        "```",
        "",
        "## Narrow-spread check",
        "",
        "Hypothesis: max ≈ mean+1.6σ and min ≈ mean−1.7σ (suspiciously tight).",
        "See `looks_narrow_symmetric` column. Process CPU affinity on Windows noted in env;",
        "hard pinning is limited — documented, not forced.",
        "",
    ]
    (out / "latency_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
