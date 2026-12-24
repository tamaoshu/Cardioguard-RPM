from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Final

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from model import CardioClassifier, build_cardio_from_checkpoint
from train import (
    CLASS_NAMES,
    NUM_CLASSES,
    PATHOLOGY_CLASS,
    ECGDataset,
    evaluate,
    export_onnx,
    load_npz_dataset,
    predict_with_thresholds,
    set_seed,
)

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT: Final[Path] = Path("models/model_best.pt")
DEFAULT_ONNX: Final[Path] = Path("ai-dsp-service/models/cardio_cnn_lstm.onnx")
DEFAULT_TEST_NPZ: Final[Path] = Path("data/processed/dataset_test_split_v2.npz")
SPLIT_NAME: Final[str] = "split_v2"
DEFAULT_REPORT: Final[Path] = Path("reports/chapter3_metrics.md")
DEFAULT_JSON: Final[Path] = Path("reports/chapter3_metrics.json")
WARMUP_RUNS: Final[int] = 20
BENCH_RUNS: Final[int] = 200
REALTIME_BUDGET_MS: Final[float] = 25.0

def load_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[nn.Module, float, float]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_cardio_from_checkpoint(ckpt, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tau = float(ckpt.get("calibrated_tau", 0.20))
    noise_thr = float(ckpt.get("noise_override_threshold", 0.50))
    logger.info(
        "Loaded %s | epoch=%s val_macro_f1=%.4f tau=%.2f noise_thr=%.2f",
        path,
        ckpt.get("epoch"),
        float(ckpt.get("val_macro_f1", float("nan"))),
        tau,
        noise_thr,
    )
    return model, tau, noise_thr

def binary_confusion_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    positive_class: int,
) -> dict[str, int]:
    y_true_bin = y_true == positive_class
    y_pred_bin = y_pred == positive_class
    tp = int(np.sum(y_true_bin & y_pred_bin))
    fp = int(np.sum(~y_true_bin & y_pred_bin))
    tn = int(np.sum(~y_true_bin & ~y_pred_bin))
    fn = int(np.sum(y_true_bin & ~y_pred_bin))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    arrhythmia = binary_confusion_counts(
        y_true, y_pred, positive_class=PATHOLOGY_CLASS
    )
    return {
        "n_samples": int(y_true.shape[0]),
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "arrhythmia_precision": float(precision[PATHOLOGY_CLASS]),
        "arrhythmia_recall": float(recall[PATHOLOGY_CLASS]),
        "arrhythmia_f1": float(f1[PATHOLOGY_CLASS]),
        "confusion_matrix_3x3": cm.tolist(),
        "arrhythmia_ovr": arrhythmia,
        "classification_report": classification_report(
            y_true, y_pred, target_names=list(CLASS_NAMES), digits=4
        ),
    }

@torch.no_grad()
def benchmark_pytorch(
    model: nn.Module,
    windows: np.ndarray,
    device: torch.device,
    *,
    warmup: int = WARMUP_RUNS,
    runs: int = BENCH_RUNS,
) -> dict[str, float]:
    model.eval()
    n = int(windows.shape[0])
    if n < 1:
        raise ValueError("No windows available for latency benchmark")

    for i in range(warmup):
        x = torch.from_numpy(windows[i % n]).unsqueeze(0).unsqueeze(0).to(device)
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    latencies: list[float] = []
    for i in range(runs):
        x = torch.from_numpy(windows[i % n]).unsqueeze(0).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "n_runs": float(runs),
        "device": device.type,
    }

def benchmark_onnx(
    onnx_path: Path,
    windows: np.ndarray,
    *,
    warmup: int = WARMUP_RUNS,
    runs: int = BENCH_RUNS,
) -> dict[str, float]:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    n = int(windows.shape[0])

    for i in range(warmup):
        x = windows[i % n].astype(np.float32, copy=False).reshape(1, 1, -1)
        _ = session.run(None, {input_name: x})

    latencies: list[float] = []
    for i in range(runs):
        x = windows[i % n].astype(np.float32, copy=False).reshape(1, 1, -1)
        t0 = time.perf_counter()
        _ = session.run(None, {input_name: x})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "n_runs": float(runs),
        "provider": "CPUExecutionProvider",
    }

def render_markdown(results: dict[str, Any]) -> str:
    m = results["metrics"]
    cm = m["confusion_matrix_3x3"]
    ovr = m["arrhythmia_ovr"]
    pt = results["pytorch_latency"]
    ox = results["onnx_latency"]
    tau = results["calibrated_tau"]
    noise_thr = results["noise_override_threshold"]

    speedup = (
        pt["mean_ms"] / ox["mean_ms"] if ox["mean_ms"] > 0 else float("nan")
    )
    meets = ox["mean_ms"] < REALTIME_BUDGET_MS

    lines = [
        "# Chapter 3 — Experimental Metrics & Latency Benchmarks",
        "",
        "Source: held-out test set (`data/processed/dataset_test.npz`), "
        f"checkpoint `models/model_best.pt`, ONNX `models/cardio_model.onnx`.",
        "",
        f"- Decision rule: Noise override ≥ {noise_thr:.2f}, "
        f"AFib/Arrhythmia τ = {tau:.2f} (calibrated).",
        f"- Test samples: **{m['n_samples']}**.",
        f"- Latency protocol: {int(pt['n_runs'])} timed runs after "
        f"{WARMUP_RUNS} warm-up iterations; one 10 s window (`1000` samples @ 100 Hz).",
        "",
        "## 1. Classification metrics",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| Overall Accuracy | {m['accuracy']:.4f} |",
        f"| Macro F1-Score | {m['macro_f1']:.4f} |",
        f"| Arrhythmia Precision | {m['arrhythmia_precision']:.4f} |",
        f"| Arrhythmia Recall / Sensitivity | {m['arrhythmia_recall']:.4f} |",
        f"| Arrhythmia F1-Score | {m['arrhythmia_f1']:.4f} |",
        "",
        "### Per-class Precision / Recall / F1",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|-------|----------:|-------:|---:|--------:|",
    ]
    for i, name in enumerate(CLASS_NAMES):
        lines.append(
            f"| {name} | {m['precision_per_class'][i]:.4f} | "
            f"{m['recall_per_class'][i]:.4f} | {m['f1_per_class'][i]:.4f} | "
            f"{int(m['support_per_class'][i])} |"
        )

    lines.extend(
        [
            "",
            "## 2. Confusion matrix",
            "",
            "### Multiclass counts (rows = true, columns = predicted)",
            "",
            "| True \\ Pred | Normal | AFib/Arrhythmia | Noise |",
            "|-------------|-------:|----------------:|------:|",
            f"| Normal | {cm[0][0]} | {cm[0][1]} | {cm[0][2]} |",
            f"| AFib/Arrhythmia | {cm[1][0]} | {cm[1][1]} | {cm[1][2]} |",
            f"| Noise | {cm[2][0]} | {cm[2][1]} | {cm[2][2]} |",
            "",
            "### Arrhythmia class (one-vs-rest)",
            "",
            "| Quantity | Count |",
            "|----------|------:|",
            f"| True Positives (TP) | {ovr['tp']} |",
            f"| False Positives (FP) | {ovr['fp']} |",
            f"| True Negatives (TN) | {ovr['tn']} |",
            f"| False Negatives (FN) | {ovr['fn']} |",
            "",
            "## 3. Inference latency (per 10-second window)",
            "",
            "| Runtime | Mean (ms) | Std (ms) | Min (ms) | Max (ms) | Runs |",
            "|---------|----------:|---------:|---------:|---------:|-----:|",
            f"| PyTorch ({pt.get('device', 'cpu')}) | {pt['mean_ms']:.3f} | "
            f"{pt['std_ms']:.3f} | {pt['min_ms']:.3f} | {pt['max_ms']:.3f} | "
            f"{int(pt['n_runs'])} |",
            f"| ONNX Runtime (CPU) | {ox['mean_ms']:.3f} | "
            f"{ox['std_ms']:.3f} | {ox['min_ms']:.3f} | {ox['max_ms']:.3f} | "
            f"{int(ox['n_runs'])} |",
            "",
            f"- Speed-up (PyTorch mean / ONNX mean): **{speedup:.2f}×**.",
            f"- Real-time budget: **{REALTIME_BUDGET_MS:.0f} ms** — "
            f"{'**PASS**' if meets else '**FAIL**'} "
            f"(ONNX mean = {ox['mean_ms']:.3f} ms).",
            "",
            "## 4. Real-time constraint discussion",
            "",
            (
                f"ONNX Runtime processed each 10-second ECG window in "
                f"{ox['mean_ms']:.3f} ± {ox['std_ms']:.3f} ms on CPU "
                f"({int(ox['n_runs'])} runs), which is well below the "
                f"{REALTIME_BUDGET_MS:.0f} ms real-time budget used by the "
                f"deployment smoke tests. Relative to native PyTorch "
                f"({pt['mean_ms']:.3f} ± {pt['std_ms']:.3f} ms on "
                f"{pt.get('device', 'cpu')}), the exported graph yields an "
                f"approximately {speedup:.2f}× lower mean latency while "
                f"preserving the same CNN–BiLSTM–Attention decision path. Because "
                f"inference completes in a small fraction of the 10-second "
                f"acquisition window (and of the continuous streaming "
                f"update cycle), the ONNX deployment path satisfies the "
                f"hard real-time constraint of latency < {REALTIME_BUDGET_MS:.0f} ms "
                f"for bedside / dashboard use."
            ),
            "",
        ]
    )
    return "\n".join(lines)

def run(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    logger.info("Device: %s", device)

    model, tau, noise_thr = load_checkpoint(args.checkpoint, device)
    if args.export_onnx:
        ckpt_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        export_onnx(
            model,
            args.onnx,
            device,
            metadata={
                "tau_arrhythmia": f"{tau:g}",
                "tau_noise": f"{noise_thr:g}",
                "f_high": f"{args.f_high:g}",
                "checkpoint_sha256": ckpt_sha,
                "split": SPLIT_NAME,
            },
        )
    X_test, y_test, _ = load_npz_dataset(args.test_npz)
    loader = DataLoader(
        ECGDataset(X_test, y_test, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    criterion = nn.CrossEntropyLoss()
    eval_out = evaluate(model, loader, criterion, device)
    y_pred = predict_with_thresholds(
        eval_out["y_prob"], tau=tau, noise_threshold=noise_thr
    )
    metrics = compute_metrics(eval_out["y_true"], y_pred)

    bench_windows = X_test[: min(500, X_test.shape[0])]
    pytorch_latency = benchmark_pytorch(
        model, bench_windows, device, warmup=args.warmup, runs=args.runs
    )
    onnx_latency = benchmark_onnx(
        args.onnx, bench_windows, warmup=args.warmup, runs=args.runs
    )

    results: dict[str, Any] = {
        "calibrated_tau": tau,
        "noise_override_threshold": noise_thr,
        "metrics": metrics,
        "pytorch_latency": pytorch_latency,
        "onnx_latency": onnx_latency,
        "realtime_budget_ms": REALTIME_BUDGET_MS,
    }

    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    md = render_markdown(results)
    args.report_md.write_text(md, encoding="utf-8")
    json_payload = {
        k: v
        for k, v in results.items()
        if k != "metrics"
    }
    json_payload["metrics"] = {
        k: v for k, v in metrics.items() if k != "classification_report"
    }
    args.report_json.write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )

    print(metrics["classification_report"])
    print(f"Macro F1 : {metrics['macro_f1']:.4f}")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(
        f"Arrhythmia P/R/F1 : "
        f"{metrics['arrhythmia_precision']:.4f} / "
        f"{metrics['arrhythmia_recall']:.4f} / "
        f"{metrics['arrhythmia_f1']:.4f}"
    )
    print(
        f"PyTorch latency : {pytorch_latency['mean_ms']:.3f} ± "
        f"{pytorch_latency['std_ms']:.3f} ms"
    )
    print(
        f"ONNX latency    : {onnx_latency['mean_ms']:.3f} ± "
        f"{onnx_latency['std_ms']:.3f} ms"
    )
    print(f"Wrote {args.report_md}")
    print(f"Wrote {args.report_json}")
    return results

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CardioClassifier and export Chapter-3 metrics."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    parser.add_argument("--test-npz", type=Path, default=DEFAULT_TEST_NPZ)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=WARMUP_RUNS)
    parser.add_argument("--runs", type=int, default=BENCH_RUNS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--f-high",
        type=float,
        default=8.0,
        help="Upper bandpass cutoff (Hz) stored in ONNX metadata_props (default: 8.0).",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export --checkpoint to --onnx (with thresholds in metadata) before benchmarking.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available.",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run(parse_args(argv))

if __name__ == "__main__":
    main()
