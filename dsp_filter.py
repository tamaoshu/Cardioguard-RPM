from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

logger = logging.getLogger(__name__)

FS: Final[int] = 100
ORDER: Final[int] = 4
F_LOW: Final[float] = 0.5
F_HIGH: Final[float] = 8.0
EPS: Final[float] = 1e-8
WINDOW_SAMPLES: Final[int] = 1000
BURN_IN_SEC: Final[float] = 2.0
BURN_IN_SAMPLES: Final[int] = int(BURN_IN_SEC * FS)  

REQUIRED_NPZ_KEYS: Final[tuple[str, ...]] = ("X", "y", "record_ids")

def design_bandpass_sos(
    fs: float = FS,
    order: int = ORDER,
    f_low: float = F_LOW,
    f_high: float = F_HIGH,
) -> np.ndarray:
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    nyquist = fs / 2.0
    if not (0.0 < f_low < f_high < nyquist):
        raise ValueError(
            f"Require 0 < f_low < f_high < fs/2; got f_low={f_low}, "
            f"f_high={f_high}, nyquist={nyquist}"
        )
    sos = butter(
        N=order,
        Wn=[f_low, f_high],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    return np.asarray(sos, dtype=np.float64)

def bandpass_filter(
    signal: np.ndarray,
    fs: float = FS,
    order: int = ORDER,
    f_low: float = F_LOW,
    f_high: float = F_HIGH,
    sos: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(signal, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D signal, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot filter an empty signal")
    if not np.isfinite(arr).all():
        raise ValueError("Signal contains NaN or Inf values")

    if arr.size < 15:
        raise ValueError(
            f"Signal length {arr.size} is too short for sosfiltfilt "
            f"(need at least 15 samples)"
        )

    coeffs = sos if sos is not None else design_bandpass_sos(fs, order, f_low, f_high)
    return sosfiltfilt(coeffs, arr)

def zscore_normalize(window: np.ndarray, eps: float = EPS) -> np.ndarray:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D window, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot normalize an empty window")

    mean = float(np.mean(arr))
    std = float(np.std(arr))
    return (arr - mean) / (std + eps)

def process_window(
    window: np.ndarray,
    sos: np.ndarray | None = None,
    fs: float = FS,
    f_high: float = F_HIGH,
) -> np.ndarray:
    filtered = bandpass_filter(window, fs=fs, f_high=f_high, sos=sos)
    normalized = zscore_normalize(filtered)
    return normalized.astype(np.float32)

def filter_npz_dataset(
    input_path: str | Path,
    output_path: str | Path,
    f_high: float = F_HIGH,
) -> Path:
    in_path = Path(input_path)
    out_path = Path(output_path)

    if not in_path.is_file():
        raise FileNotFoundError(f"Input NPZ not found: {in_path}")

    with np.load(in_path) as data:
        missing = [k for k in REQUIRED_NPZ_KEYS if k not in data]
        if missing:
            raise KeyError(f"Missing NPZ keys {missing} in {in_path}")
        X = np.asarray(data["X"])
        y = np.asarray(data["y"])
        record_ids = np.asarray(data["record_ids"])

    if X.ndim != 2:
        raise ValueError(f"Expected X with shape (N, L), got {X.shape}")
    if X.shape[0] == 0:
        raise ValueError(f"Empty X array in {in_path}")
    if y.shape[0] != X.shape[0] or record_ids.shape[0] != X.shape[0]:
        raise ValueError(
            f"Length mismatch: X={X.shape[0]}, y={y.shape[0]}, "
            f"record_ids={record_ids.shape[0]}"
        )

    sos = design_bandpass_sos(f_high=f_high)
    X_out = np.empty_like(X, dtype=np.float32)
    n_failed = 0

    for i in range(X.shape[0]):
        try:
            X_out[i] = process_window(X[i], sos=sos, fs=FS, f_high=f_high)
        except ValueError as exc:
            n_failed += 1
            logger.warning("Window %d failed (%s); writing zeros", i, exc)
            X_out[i] = 0.0

    if n_failed:
        logger.warning("Failed to process %d / %d windows", n_failed, X.shape[0])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X_out, y=y, record_ids=record_ids)
    logger.info(
        "Wrote %s | X=%s y=%s record_ids=%s",
        out_path,
        X_out.shape,
        y.shape,
        record_ids.shape,
    )
    return out_path

def generate_comparison_plot(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray,
    fs: float = FS,
    save_path: str | Path = "reports/dsp_filter_comparison.png",
) -> Path:
    raw = np.asarray(raw_signal, dtype=np.float64)
    filt = np.asarray(filtered_signal, dtype=np.float64)

    if raw.ndim != 1 or filt.ndim != 1:
        raise ValueError(
            f"Expected 1-D arrays, got raw={raw.shape}, filtered={filt.shape}"
        )
    if raw.size == 0 or filt.size == 0:
        raise ValueError("Cannot plot empty signals")
    if raw.shape[0] != filt.shape[0]:
        raise ValueError(
            f"Length mismatch: raw={raw.shape[0]}, filtered={filt.shape[0]}"
        )
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    t = np.arange(raw.shape[0], dtype=np.float64) / float(fs)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(t, raw, color="#1f4e79", linewidth=0.9, label="Raw Resampled ECG")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Raw Resampled ECG")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        t,
        filt,
        color="#b85c38",
        linewidth=0.9,
        label="Bandpass Filtered & Normalized ECG",
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Z-score")
    axes[1].set_title("Bandpass Filtered & Normalized ECG")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.suptitle("ECG DSP Filter Comparison (10 s window)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved comparison plot to %s", out)
    return out

def generate_continuous_verification_plot(
    raw_dir: str | Path = "data/raw",
    record_id: int = 100,
    start_idx: int = 5000,
    end_idx: int = 6000,
    fs: float = FS,
    f_high: float = F_HIGH,
    save_path: str | Path = "reports/dsp_filter_comparison.png",
) -> Path:
    from preprocess_data import load_ecg_signal, resample_signal

    if end_idx <= start_idx:
        raise ValueError(f"Require end_idx > start_idx, got [{start_idx}, {end_idx})")

    csv_path = Path(raw_dir) / f"{record_id}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing recording: {csv_path}")

    signal_rs = resample_signal(load_ecg_signal(csv_path))
    sos = design_bandpass_sos(fs=fs, order=ORDER, f_low=F_LOW, f_high=f_high)
    signal_filt = sosfiltfilt(sos, signal_rs).astype(np.float64)

    if signal_filt.shape[0] <= BURN_IN_SAMPLES:
        raise ValueError(
            f"Record {record_id} too short for burn-in "
            f"({signal_filt.shape[0]} <= {BURN_IN_SAMPLES})"
        )

    raw_trim = signal_rs[BURN_IN_SAMPLES:]
    filt_trim = signal_filt[BURN_IN_SAMPLES:]
    if end_idx > filt_trim.shape[0]:
        raise ValueError(
            f"Slice [{start_idx}:{end_idx}) exceeds trimmed length {filt_trim.shape[0]}"
        )

    raw_seg = raw_trim[start_idx:end_idx]
    filt_seg = filt_trim[start_idx:end_idx]
    filt_norm = zscore_normalize(filt_seg)

    t = np.arange(filt_seg.shape[0], dtype=np.float64) / float(fs)
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    axes[0].plot(t, raw_seg, color="#1f4e79", linewidth=0.9, label="Raw Resampled ECG")
    axes[0].set_ylabel("Amplitude (ADC)")
    axes[0].set_title(
        f"Record {record_id}: raw resampled "
        f"(post burn-in samples {start_idx}–{end_idx})"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        t,
        filt_norm,
        color="#b85c38",
        linewidth=0.9,
        label="Continuous Bandpass + Z-score",
    )
    axes[1].axhline(0.0, color="gray", linewidth=0.6, linestyle="--", alpha=0.7)
    axes[1].set_ylim(-2.5, 5.5)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Z-score")
    axes[1].set_title(
        "Continuous Butterworth bandpass + Z-score "
        "(no per-window edge transient)"
    )
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    z_min = float(np.min(filt_norm))
    z_max = float(np.max(filt_norm))
    fig.suptitle(
        f"Continuous DSP verification | Z-score range [{z_min:.2f}, {z_max:.2f}]",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(
        "Saved continuous verification plot to %s | Z=[%.2f, %.2f]",
        out,
        z_min,
        z_max,
    )
    return out

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "DSP helpers: optional NPZ batch filtering and continuous-recording "
            "verification plots for the ECG pipeline."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/dataset_train.npz"),
        help="Input NPZ path (default: data/processed/dataset_train.npz)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/dataset_train_filtered.npz"),
        help="Output NPZ path (default: data/processed/dataset_train_filtered.npz)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Raw MIT-BIH CSV directory for --plot (default: data/raw)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help=(
            "Generate reports/dsp_filter_comparison.png from Record 100 "
            "samples 5000–6000 after continuous filter + burn-in"
        ),
    )
    parser.add_argument(
        "--f-high",
        type=float,
        default=F_HIGH,
        help=f"Upper bandpass cutoff frequency in Hz (default: {F_HIGH})",
    )
    parser.add_argument(
        "--skip-npz",
        action="store_true",
        help="Only generate the plot; do not run filter_npz_dataset",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging",
    )
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.plot:
        generate_continuous_verification_plot(raw_dir=args.raw_dir, f_high=args.f_high)

    if not args.skip_npz:
        filter_npz_dataset(args.input, args.output, f_high=args.f_high)

if __name__ == "__main__":
    main()
