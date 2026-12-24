from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from scipy.signal import resample_poly, sosfiltfilt

from dsp_filter import design_bandpass_sos, zscore_normalize

logger = logging.getLogger(__name__)

FS_ORIG: Final[int] = 360
FS_TARGET: Final[int] = 100
WINDOW_SEC: Final[float] = 10.0
STEP_SEC: Final[float] = 2.0
WINDOW_SAMPLES: Final[int] = int(WINDOW_SEC * FS_TARGET)  
STEP_SAMPLES: Final[int] = int(STEP_SEC * FS_TARGET)  
RESAMPLE_UP: Final[int] = 5
RESAMPLE_DOWN: Final[int] = 18  

FILTER_ORDER: Final[int] = 4
F_LOW: Final[float] = 0.5
F_HIGH: Final[float] = 8.0
BURN_IN_SEC: Final[float] = 2.0
BURN_IN_SAMPLES: Final[int] = int(BURN_IN_SEC * FS_TARGET)  
ZSCORE_EPS: Final[float] = 1e-8

ADC_PEAK_THRESHOLD: Final[float] = 50.0
ADC_MAX: Final[float] = 2047.0
MV_MAX: Final[float] = 5.0
FLAT_STD_EPS: Final[float] = 1e-6

NOISE_DILATE_SAMPLES: Final[int] = 50
AFIB_DILATE_SAMPLES: Final[int] = 25
NOISE_FRAC_MIN: Final[float] = 0.10
AFIB_FRAC_MIN: Final[float] = 0.05
AMBIGUOUS_NOISE_FRAC: Final[float] = 0.10
AMBIGUOUS_AFIB_FRAC: Final[float] = 0.20

LABEL_NORMAL: Final[int] = 0
LABEL_AFIB: Final[int] = 1
LABEL_NOISE: Final[int] = 2
CLASS_NAMES: Final[dict[int, str]] = {
    LABEL_NORMAL: "Normal",
    LABEL_AFIB: "AFib/Arrhythmia",
    LABEL_NOISE: "Noise",
}

PACEMAKER_RECORDS: Final[frozenset[int]] = frozenset({102, 104, 107, 217})

NORMAL_BEATS: Final[frozenset[str]] = frozenset({"N", "L", "R", "e", "j"})
NORMAL_RHYTHMS: Final[frozenset[str]] = frozenset({"(N", "(SBR"})

AFIB_BEATS: Final[frozenset[str]] = frozenset(
    {"A", "a", "J", "S", "V", "F", "E", "!", "[", "]", "x"}
)
AFIB_RHYTHMS: Final[frozenset[str]] = frozenset(
    {
        "(AFIB",
        "(AFL",
        "(AB",
        "(B",
        "(T",
        "(VT",
        "(VFL",
        "(SVTA",
        "(BII",
        "(IVR",
        "(NOD",
        "(PREX",
    }
)

NOISE_SYMBOLS: Final[frozenset[str]] = frozenset(
    {"|", "Q", "/", "f", "U", "T", "TS", "~"}
)

DEFAULT_RHYTHM: Final[str] = "(N"

SUBSET_DEBUG: Final[frozenset[int]] = frozenset(
    {100, 115, 201, 202, 203, 219, 105, 108}
)
SUBSET_AAMI_TRAIN: Final[frozenset[int]] = frozenset(
    {
        101,
        106,
        108,
        109,
        112,
        114,
        115,
        116,
        118,
        119,
        122,
        124,
        201,
        203,
        205,
        207,
        208,
        209,
        215,
        220,
        223,
        230,
    }
)
SUBSET_AAMI_TEST: Final[frozenset[int]] = frozenset(
    {
        100,
        103,
        105,
        111,
        113,
        117,
        121,
        123,
        200,
        202,
        210,
        212,
        213,
        214,
        219,
        221,
        222,
        228,
        231,
        232,
        233,
        234,
    }
)

SUBSET_PRESETS: Final[dict[str, frozenset[int] | None]] = {
    "all": None,
    "debug": SUBSET_DEBUG,
    "aami_train": SUBSET_AAMI_TRAIN,
    "aami_test": SUBSET_AAMI_TEST,
}

def discover_record_ids(raw_dir: Path) -> list[int]:
    csv_ids: set[int] = set()
    for path in raw_dir.glob("*.csv"):
        match = re.fullmatch(r"(\d+)", path.stem)
        if match is not None:
            csv_ids.add(int(match.group(1)))

    ann_ids: set[int] = set()
    for path in raw_dir.glob("*annotations.txt"):
        match = re.fullmatch(r"(\d+)annotations", path.stem)
        if match is not None:
            ann_ids.add(int(match.group(1)))

    paired = sorted(csv_ids & ann_ids)
    missing_ann = sorted(csv_ids - ann_ids)
    missing_csv = sorted(ann_ids - csv_ids)
    if missing_ann:
        logger.warning("CSV without annotations (skipped): %s", missing_ann)
    if missing_csv:
        logger.warning("Annotations without CSV (skipped): %s", missing_csv)
    return paired

def select_record_ids(
    available: list[int],
    subset: str,
    exclude: frozenset[int] = PACEMAKER_RECORDS,
) -> list[int]:
    if subset not in SUBSET_PRESETS:
        raise ValueError(
            f"Unknown subset {subset!r}. Expected one of {sorted(SUBSET_PRESETS)}"
        )

    preset = SUBSET_PRESETS[subset]
    selected = [rid for rid in available if rid not in exclude]
    if preset is not None:
        selected = [rid for rid in selected if rid in preset]

    missing_from_disk = sorted(set(preset or ()) - set(available) - exclude) if preset else []
    if missing_from_disk:
        logger.warning(
            "Subset %r references records not found on disk: %s",
            subset,
            missing_from_disk,
        )
    return sorted(selected)

def _normalize_column_name(name: str) -> str:
    return str(name).strip().strip("'").strip('"').strip()

def load_ecg_signal(csv_path: Path) -> np.ndarray:
    
    df = pd.read_csv(csv_path)
    df.columns = [_normalize_column_name(c) for c in df.columns]

    if "MLII" not in df.columns:
        raise ValueError(f"Missing 'MLII' column in {csv_path}")

    signal = df["MLII"].to_numpy(dtype=np.float64)
    if signal.size == 0:
        raise ValueError(f"Empty MLII signal in {csv_path}")
    return signal

_ANN_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*"
    r"(?P<Time>\S+)\s+"
    r"(?P<Sample>\d+)\s+"
    r"(?P<Type>\S+)\s+"
    r"(?P<Sub>-?\d+)\s+"
    r"(?P<Chan>-?\d+)\s+"
    r"(?P<Num>\S+)"
    r"(?:\s+(?P<Aux>\S+))?"
    r"\s*$"
)

def load_annotations(txt_path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    skipped = 0
    with txt_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            if line_no == 1 and "Sample" in line and "Type" in line:
                continue
            match = _ANN_LINE_RE.match(line)
            if match is None:
                skipped += 1
                logger.debug("Unparsed annotation line %d in %s: %r", line_no, txt_path, line)
                continue
            groups = match.groupdict()
            rows.append(
                {
                    "Time": groups["Time"],
                    "Sample #": int(groups["Sample"]),
                    "Type": groups["Type"],
                    "Sub": int(groups["Sub"]),
                    "Chan": int(groups["Chan"]),
                    "Num": groups["Num"],
                    "Aux": groups["Aux"] or "",
                }
            )

    if skipped:
        logger.warning("Skipped %d unparsable annotation lines in %s", skipped, txt_path)
    if not rows:
        raise ValueError(f"No annotation rows in {txt_path}")

    df = pd.DataFrame(rows)
    df["Type"] = df["Type"].astype(str).str.strip()
    df["Aux"] = df["Aux"].fillna("").astype(str).str.strip()
    df["Sample #"] = df["Sample #"].astype(np.int64)
    return df

def resample_signal(signal: np.ndarray) -> np.ndarray:
    if signal.ndim != 1:
        raise ValueError(f"Expected 1-D signal, got shape {signal.shape}")
    if signal.size == 0:
        raise ValueError("Cannot resample an empty signal")
    return resample_poly(signal, up=RESAMPLE_UP, down=RESAMPLE_DOWN).astype(np.float64)

def remap_annotation_indices(
    sample_indices: np.ndarray,
    n_samples_new: int,
) -> np.ndarray:
    if n_samples_new <= 0:
        raise ValueError("n_samples_new must be positive")
    idx_new = np.round(sample_indices.astype(np.float64) * FS_TARGET / FS_ORIG).astype(
        np.int64
    )
    return np.clip(idx_new, 0, n_samples_new - 1)

def rhythm_to_label(rhythm: str) -> int | None:
    if rhythm in NORMAL_RHYTHMS:
        return LABEL_NORMAL
    if rhythm in AFIB_RHYTHMS:
        return LABEL_AFIB
    return None

def build_sample_label_timeline(
    n_samples: int,
    ann_indices: np.ndarray,
    ann_types: np.ndarray,
    ann_aux: np.ndarray,
) -> np.ndarray:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    labels = np.full(n_samples, LABEL_NORMAL, dtype=np.int64)
    active_rhythm = DEFAULT_RHYTHM
    active_rhythm_label = LABEL_NORMAL

    order = np.argsort(ann_indices, kind="mergesort")
    cursor = 0

    for ord_i in order:
        idx = int(ann_indices[ord_i])
        typ = str(ann_types[ord_i])
        aux = str(ann_aux[ord_i])

        if idx > cursor:
            labels[cursor:idx] = active_rhythm_label

        if typ == "+":
            mapped = rhythm_to_label(aux)
            if mapped is None:
                if aux:
                    logger.warning(
                        "Unrecognized rhythm Aux %r at sample %d; keeping %r",
                        aux,
                        idx,
                        active_rhythm,
                    )
            else:
                active_rhythm = aux
                active_rhythm_label = mapped
            labels[idx] = active_rhythm_label
        elif typ in NOISE_SYMBOLS:
            labels[idx] = LABEL_NOISE
        elif typ in AFIB_BEATS:
            labels[idx] = LABEL_AFIB
        elif typ in NORMAL_BEATS:
            if active_rhythm_label == LABEL_AFIB:
                labels[idx] = LABEL_AFIB
            else:
                labels[idx] = LABEL_NORMAL
        else:
            labels[idx] = active_rhythm_label

        cursor = idx + 1

    if cursor < n_samples:
        labels[cursor:] = active_rhythm_label

    return labels

def is_invalid_amplitude(window: np.ndarray) -> bool:
    if window.size == 0:
        return True
    if not np.isfinite(window).all():
        return True
    if float(np.std(window)) < FLAT_STD_EPS:
        return True

    peak = float(np.max(np.abs(window)))
    if peak > ADC_PEAK_THRESHOLD:
        return peak > ADC_MAX
    return peak > MV_MAX

def _dilated_coverage(mask: np.ndarray, dilate: int) -> float:
    if mask.size == 0:
        return 0.0
    raw = float(np.mean(mask))
    if raw <= 0.0:
        return 0.0
    if dilate <= 0 or raw >= 0.3:
        return raw

    idx = np.flatnonzero(mask)
    covered = np.zeros(mask.shape[0], dtype=bool)
    width = 2 * dilate + 1
    impulse = mask.astype(np.float32)
    kernel = np.ones(width, dtype=np.float32)
    covered = np.convolve(impulse, kernel, mode="same") > 0
    return float(np.mean(covered))

def label_window(sample_labels: np.ndarray) -> int | None:
    if sample_labels.size == 0:
        return None

    noise_frac = _dilated_coverage(
        sample_labels == LABEL_NOISE, NOISE_DILATE_SAMPLES
    )
    afib_frac = _dilated_coverage(
        sample_labels == LABEL_AFIB, AFIB_DILATE_SAMPLES
    )

    if noise_frac >= AMBIGUOUS_NOISE_FRAC and afib_frac >= AMBIGUOUS_AFIB_FRAC:
        return None
    if noise_frac >= NOISE_FRAC_MIN:
        return LABEL_NOISE
    if afib_frac >= AFIB_FRAC_MIN:
        return LABEL_AFIB
    return LABEL_NORMAL

def segment_and_label_with_starts(
    signal: np.ndarray,
    sample_labels: np.ndarray,
    *,
    label_signal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if signal.ndim != 1 or sample_labels.ndim != 1:
        raise ValueError("signal and sample_labels must be 1-D")
    if signal.shape[0] != sample_labels.shape[0]:
        raise ValueError(
            f"Length mismatch: signal={signal.shape[0]}, labels={sample_labels.shape[0]}"
        )
    if label_signal is not None:
        if label_signal.ndim != 1 or label_signal.shape[0] != signal.shape[0]:
            raise ValueError(
                f"Length mismatch: label_signal={label_signal.shape}, signal={signal.shape}"
            )

    n_samples = signal.shape[0]
    if n_samples < WINDOW_SAMPLES:
        logger.warning(
            "Recording too short for one window (%d < %d samples)",
            n_samples,
            WINDOW_SAMPLES,
        )
        return (
            np.empty((0, WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    starts = np.arange(0, n_samples - WINDOW_SAMPLES + 1, STEP_SAMPLES, dtype=np.int64)
    kept_windows: list[np.ndarray] = []
    kept_labels: list[int] = []
    kept_starts: list[int] = []
    n_ambiguous = 0

    for start in starts:
        end = int(start) + WINDOW_SAMPLES
        window = signal[start:end]
        amp_window = label_signal[start:end] if label_signal is not None else window
        if is_invalid_amplitude(amp_window):
            label: int | None = LABEL_NOISE
        else:
            label = label_window(sample_labels[start:end])

        if label is None:
            n_ambiguous += 1
            continue

        window_norm = zscore_normalize(window, eps=ZSCORE_EPS)
        kept_windows.append(window_norm.astype(np.float32, copy=False))
        kept_labels.append(int(label))
        kept_starts.append(int(start))

    if n_ambiguous:
        logger.info(
            "Excluded %d ambiguous windows (mixed Noise+AFib coverage)",
            n_ambiguous,
        )

    if not kept_windows:
        return (
            np.empty((0, WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )

    X = np.stack(kept_windows, axis=0)
    y = np.asarray(kept_labels, dtype=np.int64)
    return X, y, np.asarray(kept_starts, dtype=np.int64)


def segment_and_label(
    signal: np.ndarray,
    sample_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    X, y, _ = segment_and_label_with_starts(signal, sample_labels)
    return X, y

def process_record(
    record_id: int,
    raw_dir: Path,
    sos: np.ndarray | None = None,
    *,
    f_high: float = F_HIGH,
    label_sos: np.ndarray | None = None,
    ref_sos: np.ndarray | None = None,
    return_metadata: bool = False,
    return_unnormalized: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None
):
    csv_path = raw_dir / f"{record_id}.csv"
    ann_path = raw_dir / f"{record_id}annotations.txt"

    if not csv_path.is_file():
        logger.error("Missing CSV for record %d: %s", record_id, csv_path)
        return None
    if not ann_path.is_file():
        logger.error("Missing annotations for record %d: %s", record_id, ann_path)
        return None

    try:
        signal = load_ecg_signal(csv_path)
        annotations = load_annotations(ann_path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.error("Failed to load record %d: %s", record_id, exc)
        return None

    try:
        signal_rs = resample_signal(signal)
        ann_idx = remap_annotation_indices(
            annotations["Sample #"].to_numpy(dtype=np.int64),
            n_samples_new=signal_rs.shape[0],
        )
        sample_labels = build_sample_label_timeline(
            n_samples=signal_rs.shape[0],
            ann_indices=ann_idx,
            ann_types=annotations["Type"].to_numpy(),
            ann_aux=annotations["Aux"].to_numpy(),
        )

        coeffs = (
            sos
            if sos is not None
            else design_bandpass_sos(
                fs=FS_TARGET, order=FILTER_ORDER, f_low=F_LOW, f_high=f_high
            )
        )
        signal_filtered = sosfiltfilt(coeffs, signal_rs).astype(np.float64)
        label_filtered = (
            sosfiltfilt(label_sos, signal_rs).astype(np.float64)
            if label_sos is not None
            else None
        )
        ref_filtered = (
            sosfiltfilt(ref_sos, signal_rs).astype(np.float64)
            if (return_unnormalized and ref_sos is not None)
            else None
        )

        if signal_filtered.shape[0] <= BURN_IN_SAMPLES + WINDOW_SAMPLES:
            logger.warning(
                "Record %d too short after burn-in (%d samples)",
                record_id,
                max(0, signal_filtered.shape[0] - BURN_IN_SAMPLES),
            )
            return None

        signal_trimmed = signal_filtered[BURN_IN_SAMPLES:]
        label_trimmed = (
            label_filtered[BURN_IN_SAMPLES:] if label_filtered is not None else None
        )
        ref_trimmed = (
            ref_filtered[BURN_IN_SAMPLES:] if ref_filtered is not None else None
        )
        sample_labels = sample_labels[BURN_IN_SAMPLES:]
        X, y, starts_100 = segment_and_label_with_starts(
            signal_trimmed, sample_labels, label_signal=label_trimmed
        )
        if not return_metadata and not return_unnormalized:
            return X, y
        starts_orig = np.rint(
            (starts_100 + BURN_IN_SAMPLES) * FS_ORIG / FS_TARGET
        ).astype(np.int64)
        fs = np.full(y.shape[0], FS_ORIG, dtype=np.int32)
        if not return_unnormalized:
            return X, y, starts_orig, fs
        if starts_100.size == 0:
            empty_raw = np.empty((0, WINDOW_SAMPLES), dtype=np.float64)
            return X, y, starts_orig, fs, empty_raw, empty_raw
        target_raw = np.stack(
            [signal_trimmed[int(s) : int(s) + WINDOW_SAMPLES] for s in starts_100],
            axis=0,
        )
        ref_source = ref_trimmed if ref_trimmed is not None else signal_trimmed
        ref_raw = np.stack(
            [ref_source[int(s) : int(s) + WINDOW_SAMPLES] for s in starts_100],
            axis=0,
        )
        return X, y, starts_orig, fs, target_raw, ref_raw
    except (ValueError, RuntimeError) as exc:
        logger.error("Failed to process record %d: %s", record_id, exc)
        return None

def print_dataset_summary(
    X: np.ndarray,
    y: np.ndarray,
    record_ids: np.ndarray,
) -> None:
    print("=== Dataset summary ===")
    print(f"X shape: {X.shape}  dtype={X.dtype}")
    print(f"y shape: {y.shape}  dtype={y.dtype}")
    print(f"record_ids shape: {record_ids.shape}  dtype={record_ids.dtype}")
    print(f"Unique records: {np.unique(record_ids).size}")
    print("Class distribution:")
    for label, name in CLASS_NAMES.items():
        count = int(np.sum(y == label))
        pct = 100.0 * count / y.size if y.size else 0.0
        print(f"  {label} ({name}): {count} ({pct:.2f}%)")
    print(f"Total segments: {y.size}")

def build_dataset(
    raw_dir: Path,
    out_path: Path,
    subset: str = "all",
    f_high: float = F_HIGH,
) -> Path:
    raw_dir = Path(raw_dir)
    out_path = Path(out_path)

    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    available = discover_record_ids(raw_dir)
    record_ids = select_record_ids(available, subset=subset)
    if not record_ids:
        raise RuntimeError(f"No records selected for subset={subset!r}")

    logger.info(
        "Processing %d records for subset=%r (f_high=%.2f Hz)",
        len(record_ids),
        subset,
        f_high,
    )

    sos = design_bandpass_sos(
        fs=FS_TARGET, order=FILTER_ORDER, f_low=F_LOW, f_high=f_high
    )
    label_sos = design_bandpass_sos(
        fs=FS_TARGET, order=FILTER_ORDER, f_low=F_LOW, f_high=F_HIGH
    )

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    rid_parts: list[np.ndarray] = []

    for rid in record_ids:
        result = process_record(rid, raw_dir, sos=sos, label_sos=label_sos)
        if result is None:
            continue
        X_rec, y_rec = result
        if X_rec.shape[0] == 0:
            logger.warning("Record %d produced zero windows; skipping", rid)
            continue
        X_parts.append(X_rec)
        y_parts.append(y_rec)
        rid_parts.append(np.full(y_rec.shape[0], rid, dtype=np.int32))
        logger.info(
            "Record %d: %d windows | Normal=%d AFib=%d Noise=%d",
            rid,
            y_rec.size,
            int(np.sum(y_rec == LABEL_NORMAL)),
            int(np.sum(y_rec == LABEL_AFIB)),
            int(np.sum(y_rec == LABEL_NOISE)),
        )

    if not X_parts:
        raise RuntimeError("No segments produced; aborting save")

    X = np.concatenate(X_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    record_ids_arr = np.concatenate(rid_parts, axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y, record_ids=record_ids_arr)
    logger.info("Wrote %s", out_path)
    print_dataset_summary(X, y, record_ids_arr)
    return out_path

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess MIT-BIH Arrhythmia recordings into labeled windows."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory with CSV signals and annotation TXT files (default: data/raw)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/processed/dataset_prepared.npz"),
        help=(
            "Output NPZ path (default: data/processed/dataset_prepared.npz). "
            "Examples: --subset aami_train --out data/processed/dataset_train.npz ; "
            "--subset aami_test --out data/processed/dataset_test.npz"
        ),
    )
    parser.add_argument(
        "--subset",
        type=str,
        choices=sorted(SUBSET_PRESETS.keys()),
        default="all",
        help="Patient subset preset (default: all)",
    )
    parser.add_argument(
        "--f-high",
        type=float,
        default=F_HIGH,
        help=f"Upper bandpass cutoff frequency in Hz (default: {F_HIGH})",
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
    build_dataset(
        raw_dir=args.raw_dir,
        out_path=args.out,
        subset=args.subset,
        f_high=args.f_high,
    )

if __name__ == "__main__":
    main()
