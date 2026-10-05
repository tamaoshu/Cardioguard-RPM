
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.gridspec import GridSpec
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from dsp_filter import FS, bandpass_filter, design_bandpass_sos
from model import CardioClassifier
from train import (
    NUM_CLASSES,
    ECGDataset,
    evaluate,
    load_npz_dataset,
    predict_with_thresholds,
    set_seed,
)

logger = logging.getLogger(__name__)

FIGURE_DPI: Final[int] = 300
DEFAULT_OUT_DIR: Final[Path] = Path("docs/figures")
DEFAULT_RAW_DIR: Final[Path] = Path("data/raw")
DEFAULT_CHECKPOINT: Final[Path] = Path("models/model_best.pt")
DEFAULT_TEST_NPZ: Final[Path] = Path("data/processed/dataset_test.npz")
DEFAULT_METRICS_JSON: Final[Path] = Path("reports/chapter3_metrics.json")

REPORT_CLASS_LABELS: Final[tuple[str, ...]] = ("Normal", "Arrhythmia", "Noise")

_RC: Final[dict[str, Any]] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.0,
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
}

def _apply_academic_style() -> None:
    plt.rcParams.update(_RC)
    sns.set_theme(style="whitegrid", rc=_RC)

def _ensure_out_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

_MITBIH_ADC_BASELINE: Final[float] = 1024.0
_MITBIH_ADC_GAIN: Final[float] = 200.0  # adu / mV

def _adc_to_mv(signal_adc: np.ndarray) -> np.ndarray:
    return (np.asarray(signal_adc, dtype=np.float64) - _MITBIH_ADC_BASELINE) / (
        _MITBIH_ADC_GAIN
    )

def _load_raw_segment_mv(
    raw_dir: Path,
    record_id: int = 100,
    start_s: float = 50.0,
    duration_s: float = 10.0,
    fs: float = float(FS),
) -> np.ndarray:
    from preprocess_data import load_ecg_signal, resample_signal

    csv_path = raw_dir / f"{record_id}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing recording: {csv_path}")

    signal_rs = resample_signal(load_ecg_signal(csv_path))
    n = int(round(duration_s * fs))
    start = int(round(start_s * fs))
    if start < 0 or start + n > signal_rs.shape[0]:
        raise ValueError(
            f"Segment [{start}:{start + n}) exceeds record length {signal_rs.size}"
        )
    segment_adc = np.asarray(signal_rs[start : start + n], dtype=np.float64)
    return _adc_to_mv(segment_adc)

def _corrupt_with_noise_and_wander(
    clean: np.ndarray,
    fs: float = float(FS),
    *,
    noise_sigma_mv: float = 0.08,
    wander_amp_mv: float = 0.35,
    wander_hz: float = 0.25,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(clean.shape[0], dtype=np.float64) / float(fs)
    noise = rng.normal(0.0, noise_sigma_mv, size=clean.shape)
    wander = wander_amp_mv * np.sin(2.0 * np.pi * wander_hz * t)
    return clean + noise + wander

def generate_dsp_before_after(
    out_path: Path,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    record_id: int = 100,
) -> Path:
    clean = _load_raw_segment_mv(raw_dir, record_id=record_id)
    noisy = _corrupt_with_noise_and_wander(clean)
    sos = design_bandpass_sos(fs=FS)
    filtered = bandpass_filter(noisy, fs=FS, sos=sos)

    t = np.arange(noisy.shape[0], dtype=np.float64) / float(FS)

    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.2), sharex=True)
    axes[0].plot(t, noisy, color="#1a365d", linewidth=0.85)
    axes[0].set_ylabel("Amplitude [mV]")
    axes[0].set_title(
        f"Raw ECG with noise and baseline wander (Record {record_id})"
    )
    axes[0].grid(True, alpha=0.35)

    axes[1].plot(t, filtered, color="#9b2c2c", linewidth=0.85)
    axes[1].axhline(0.0, color="0.45", linewidth=0.6, linestyle="--")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Amplitude [mV]")
    axes[1].set_title(
        "Butterworth bandpass filtered ECG "
        f"(order=4, [{0.5}, {8.0}] Hz @ {FS} Hz)"
    )
    axes[1].grid(True, alpha=0.35)

    fig.suptitle(
        "DSP preprocessing: before and after bandpass filtering",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    logger.info("Saved Figure 1 → %s", out_path)
    return out_path

def _load_cm_from_metrics_json(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    cm = payload.get("metrics", {}).get("confusion_matrix_3x3")
    if cm is None:
        return None
    arr = np.asarray(cm, dtype=np.float64)
    if arr.shape != (NUM_CLASSES, NUM_CLASSES):
        raise ValueError(f"Unexpected CM shape in {path}: {arr.shape}")
    return arr

def _compute_cm_from_checkpoint(
    checkpoint: Path,
    test_npz: Path,
    *,
    batch_size: int = 64,
    device_cpu: bool = True,
) -> np.ndarray:
    import torch
    import torch.nn as nn

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    device = torch.device(
        "cpu" if device_cpu or not torch.cuda.is_available() else "cuda"
    )
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = CardioClassifier(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    tau = float(ckpt.get("calibrated_tau", 0.20))
    noise_thr = float(ckpt.get("noise_override_threshold", 0.50))

    X_test, y_test, _ = load_npz_dataset(test_npz)
    loader = DataLoader(
        ECGDataset(X_test, y_test, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    eval_out = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    y_pred = predict_with_thresholds(
        eval_out["y_prob"], tau=tau, noise_threshold=noise_thr
    )
    return confusion_matrix(
        eval_out["y_true"], y_pred, labels=list(range(NUM_CLASSES))
    ).astype(np.float64)

def generate_confusion_matrix_report(
    out_path: Path,
    *,
    metrics_json: Path = DEFAULT_METRICS_JSON,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    test_npz: Path = DEFAULT_TEST_NPZ,
) -> Path:
    cm_abs = _load_cm_from_metrics_json(metrics_json)
    if cm_abs is None:
        logger.info(
            "Metrics JSON not found (%s); evaluating checkpoint %s",
            metrics_json,
            checkpoint,
        )
        cm_abs = _compute_cm_from_checkpoint(checkpoint, test_npz)
    else:
        logger.info("Loaded confusion matrix counts from %s", metrics_json)

    row_sums = cm_abs.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1.0)
    cm_norm = cm_abs / row_sums

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Row-normalized rate", "shrink": 0.85},
        xticklabels=list(REPORT_CLASS_LABELS),
        yticklabels=list(REPORT_CLASS_LABELS),
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Normalized confusion matrix (held-out test set)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    logger.info("Saved Figure 2 → %s", out_path)
    return out_path

def _synthetic_ecg(n: int, fs: float = float(FS), seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64) / fs

    hr_hz = 1.2
    qrs = np.exp(-((t % (1.0 / hr_hz) - 0.08) ** 2) / (2 * 0.004**2))
    baseline = 0.15 * np.sin(2.0 * np.pi * 0.2 * t)
    noise = 0.02 * rng.normal(size=n)
    return qrs + baseline + noise

async def _simulate_backpressure(
    *,
    duration_s: float = 30.0,
    base_packet_hz: float = 10.0,
    samples_per_packet: int = 10,
    overload_factor: float = 3.0,
    overload_start_s: float = 8.0,
    overload_end_s: float = 18.0,
    process_every_s: float = 2.0,
) -> dict[str, np.ndarray]:

    from backend.buffer import CAPACITY, ECGRingBuffer

    buf = ECGRingBuffer(capacity=CAPACITY)
    bytes_per_sample = 8  # float64 in the Python deque payload

    t_points: list[float] = []
    arrival_rate: list[float] = []
    buffer_samples: list[int] = []
    buffer_bytes: list[float] = []
    latency_ms: list[float] = []
    latency_t: list[float] = []

    sim_t = 0.0
    next_process_t = 0.0
    sample_cursor = 0
    stream = _synthetic_ecg(int(duration_s * FS) + CAPACITY + 1000)

    while sim_t < duration_s:
        in_burst = overload_start_s <= sim_t < overload_end_s
        rate = base_packet_hz * (overload_factor if in_burst else 1.0)
        dt = 1.0 / rate
        n = samples_per_packet
        chunk = stream[sample_cursor : sample_cursor + n]
        if chunk.size < n:
            break
        sample_cursor += n
        await buf.append_samples(chunk.tolist())

        t_points.append(sim_t)
        arrival_rate.append(rate)
        buffer_samples.append(buf.count)
        buffer_bytes.append(buf.count * bytes_per_sample / 1024.0)  # KiB

        if buf.is_ready() and sim_t >= next_process_t:
            t0 = time.perf_counter()
            _ = await buf.get_inference_window()

            await buf.consume_step()
            lat = (time.perf_counter() - t0) * 1000.0
            latency_ms.append(lat)
            latency_t.append(sim_t)
            next_process_t = sim_t + process_every_s

        sim_t += dt

    return {
        "t": np.asarray(t_points, dtype=np.float64),
        "arrival_rate_hz": np.asarray(arrival_rate, dtype=np.float64),
        "buffer_samples": np.asarray(buffer_samples, dtype=np.float64),
        "buffer_kib": np.asarray(buffer_bytes, dtype=np.float64),
        "latency_t": np.asarray(latency_t, dtype=np.float64),
        "latency_ms": np.asarray(latency_ms, dtype=np.float64),
        "capacity": np.asarray([CAPACITY], dtype=np.float64),
    }

def generate_backpressure_latency(out_path: Path) -> Path:
    from backend.buffer import CAPACITY

    series = asyncio.run(_simulate_backpressure())
    t = series["t"]
    rate = series["arrival_rate_hz"]
    mem = series["buffer_kib"]
    lat_t = series["latency_t"]
    lat = series["latency_ms"]
    cap_kib = CAPACITY * 8 / 1024.0

    fig = plt.figure(figsize=(8.5, 7.2))
    gs = GridSpec(3, 1, height_ratios=[1.0, 1.0, 1.0], hspace=0.35)

    ax0 = fig.add_subplot(gs[0])
    ax0.plot(t, rate, color="#2b6cb0", linewidth=1.1)
    ax0.fill_between(t, 0, rate, color="#2b6cb0", alpha=0.15)
    ax0.set_ylabel("Packet rate [Hz]")
    ax0.set_title("Packet arrival rate (nominal → burst overload → recovery)")
    ax0.set_xlim(t[0], t[-1])
    ax0.grid(True, alpha=0.35)

    ax1 = fig.add_subplot(gs[1], sharex=ax0)
    ax1.plot(t, mem, color="#276749", linewidth=1.1, label="Ring-buffer memory")
    ax1.axhline(
        cap_kib,
        color="#c53030",
        linestyle="--",
        linewidth=1.0,
        label=f"Capacity ceiling ({CAPACITY} samples ≈ {cap_kib:.2f} KiB)",
    )
    ax1.set_ylabel("Buffer memory [KiB]")
    ax1.set_title("Bounded FIFO occupancy (no unbounded growth / memory leak)")
    ax1.set_ylim(0, cap_kib * 1.15)
    ax1.legend(loc="lower right", frameon=True)
    ax1.grid(True, alpha=0.35)

    ax1b = ax1.twinx()
    ax1b.set_ylabel("Samples in buffer")
    ax1b.set_ylim(0, CAPACITY * 1.15)

    ax1b.spines["top"].set_visible(False)

    ax2 = fig.add_subplot(gs[2], sharex=ax0)
    if lat.size:
        ax2.plot(
            lat_t,
            lat,
            color="#6b46c1",
            marker="o",
            markersize=3.5,
            linewidth=1.0,
            label="get_inference_window latency",
        )
        ax2.axhline(
            50.0,
            color="#c53030",
            linestyle="--",
            linewidth=1.0,
            label="Real-time budget (50 ms)",
        )
        ax2.legend(loc="upper right", frameon=True)
    ax2.set_xlabel("Simulation time [s]")
    ax2.set_ylabel("Latency [ms]")
    ax2.set_title("DSP windowing latency under variable load")
    ax2.grid(True, alpha=0.35)

    fig.suptitle(
        "Backpressure behaviour of the fixed-capacity ECG ring buffer",
        fontsize=13,
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI)
    plt.close(fig)
    logger.info("Saved Figure 3 → %s", out_path)
    return out_path

def generate_all(
    out_dir: Path,
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    metrics_json: Path = DEFAULT_METRICS_JSON,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    test_npz: Path = DEFAULT_TEST_NPZ,
) -> dict[str, Path]:
    _apply_academic_style()
    out = _ensure_out_dir(out_dir)
    paths = {
        "dsp_before_after": generate_dsp_before_after(
            out / "dsp_before_after.png", raw_dir=raw_dir
        ),
        "confusion_matrix_report": generate_confusion_matrix_report(
            out / "confusion_matrix_report.png",
            metrics_json=metrics_json,
            checkpoint=checkpoint,
            test_npz=test_npz,
        ),
        "backpressure_latency": generate_backpressure_latency(
            out / "backpressure_latency.png"
        ),
    }
    return paths

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate internship-report figures into docs/figures/."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory (default: docs/figures)",
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_METRICS_JSON)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--test-npz", type=Path, default=DEFAULT_TEST_NPZ)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    set_seed(args.seed)
    paths = generate_all(
        args.out_dir,
        raw_dir=args.raw_dir,
        metrics_json=args.metrics_json,
        checkpoint=args.checkpoint,
        test_npz=args.test_npz,
    )
    print("Generated figures:")
    for key, path in paths.items():
        print(f"  {key}: {path}")

if __name__ == "__main__":
    main()
