from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from scipy.signal import resample_poly, sosfiltfilt

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent

import preprocess_data as pp
from dsp_filter import design_bandpass_sos

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR: Final[Path] = _REPO_ROOT / "data" / "raw"
DEFAULT_NSTDB_DIR: Final[Path] = _REPO_ROOT / "data" / "external" / "nstdb"
DEFAULT_AFDB_DIR: Final[Path] = _REPO_ROOT / "data" / "external" / "afdb"
DEFAULT_SPLIT_CONFIG: Final[Path] = _REPO_ROOT / "splits" / "split_v2.json"
DEFAULT_TRAIN_OUT: Final[Path] = (
    _REPO_ROOT / "data" / "processed" / "dataset_train_split_v2.npz"
)
DEFAULT_TEST_OUT: Final[Path] = (
    _REPO_ROOT / "data" / "processed" / "dataset_test_split_v2.npz"
)

AFDB_SKIP: Final[frozenset[str]] = frozenset({"00735", "03665"})
AFDB_FS: Final[int] = 250
AFDB_MAX_SECONDS: Final[int] = 1800
NSTDB_FS: Final[int] = 360
NSTDB_SNR_MAX: Final[int] = 0
NSTDB_NOISE_TRACKS: Final[tuple[str, ...]] = ("bw", "em", "ma")
MIX_SNR_LEVELS_DB: Final[tuple[int, ...]] = (-6, 0)
MIX_FRACTION_OF_NORMAL: Final[float] = 0.50
MILD_NOISE_SNR_LEVELS_DB: Final[tuple[int, ...]] = (6, 12)
MILD_NOISE_FRACTION_OF_NORMAL: Final[float] = 0.15
SEED: Final[int] = 42
NO_NOISE_START: Final[int] = -1
LABEL_REF_F_HIGH: Final[float] = 8.0
SNR_REF_F_HIGH: Final[float] = 40.0

AFDB_NORMAL_RHYTHMS: Final[frozenset[str]] = frozenset({"(N", "(N)", "N"})
AFDB_AFIB_RHYTHMS: Final[frozenset[str]] = frozenset(
    {
        "(AFIB",
        "(AFIB)",
        "(AFL",
        "(AFL)",
        "(AF",
        "AFIB",
        "AFL",
    }
)
AFDB_OTHER_ARRHYTHMIA: Final[frozenset[str]] = frozenset(
    {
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
        "(SBR",
        "(J",
    }
)


@dataclass(frozen=True)
class WindowSet:

    X: np.ndarray
    y: np.ndarray
    record_ids: np.ndarray
    window_starts: np.ndarray
    fs: np.ndarray
    noise_tracks: np.ndarray
    noise_starts: np.ndarray
    noise_fs: np.ndarray

    def __post_init__(self) -> None:
        n = int(self.y.shape[0])
        arrays = {
            "X": self.X,
            "record_ids": self.record_ids,
            "window_starts": self.window_starts,
            "fs": self.fs,
            "noise_tracks": self.noise_tracks,
            "noise_starts": self.noise_starts,
            "noise_fs": self.noise_fs,
        }
        for name, value in arrays.items():
            if value.shape[0] != n:
                raise ValueError(f"{name} has {value.shape[0]} rows; expected {n}")

    def take(self, indices: np.ndarray) -> "WindowSet":
        return WindowSet(
            self.X[indices],
            self.y[indices],
            self.record_ids[indices],
            self.window_starts[indices],
            self.fs[indices],
            self.noise_tracks[indices],
            self.noise_starts[indices],
            self.noise_fs[indices],
        )


def _window_set(
    X: np.ndarray,
    y: np.ndarray,
    record_ids: np.ndarray,
    window_starts: np.ndarray,
    fs: np.ndarray,
    *,
    noise_tracks: np.ndarray | None = None,
    noise_starts: np.ndarray | None = None,
    noise_fs: np.ndarray | None = None,
) -> WindowSet:
    n = int(y.shape[0])
    return WindowSet(
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(y, dtype=np.int64),
        record_ids=np.asarray(record_ids, dtype=np.int32),
        window_starts=np.asarray(window_starts, dtype=np.int64),
        fs=np.asarray(fs, dtype=np.int32),
        noise_tracks=(
            np.full(n, "", dtype="<U2")
            if noise_tracks is None
            else np.asarray(noise_tracks, dtype="<U2")
        ),
        noise_starts=(
            np.full(n, NO_NOISE_START, dtype=np.int64)
            if noise_starts is None
            else np.asarray(noise_starts, dtype=np.int64)
        ),
        noise_fs=(
            np.zeros(n, dtype=np.int32)
            if noise_fs is None
            else np.asarray(noise_fs, dtype=np.int32)
        ),
    )


def _empty_window_set() -> WindowSet:
    return _window_set(
        np.empty((0, pp.WINDOW_SAMPLES), dtype=np.float32),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.int32),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.int32),
    )


def load_split_config(path: Path) -> dict[str, dict[str, set[str]] | int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("version", -1)) != 2:
        raise ValueError(f"Expected split version 2 in {path}")
    seed = int(payload.get("seed", -1))
    if seed != SEED:
        raise ValueError(
            f"Split seed {seed} differs from dataset builder seed {SEED}; "
            "make seed propagation explicit before changing it"
        )

    def parse_side(key: str) -> dict[str, set[str]]:
        parsed = {"MIT-BIH": set(), "AFDB": set(), "NSTDB": set()}
        for value in payload.get(key, []):
            source, separator, name = str(value).partition(":")
            if not separator or source not in parsed or not name:
                raise ValueError(f"Invalid source-qualified record {value!r} in {key}")
            parsed[source].add(name)
        return parsed

    train = parse_side("train_record_ids")
    test = parse_side("test_record_ids")
    overlap = {
        f"{source}:{name}"
        for source in train
        for name in train[source] & test[source]
    }
    if overlap:
        raise ValueError(f"Record IDs occur in both split sides: {sorted(overlap)}")
    return {"seed": seed, "train": train, "test": test}

def _parse_nstdb_snr(record_name: str) -> int | None:
    match = re.fullmatch(r"(118|119)e(_?\d+)", record_name)
    if match is None:
        return None
    tag = match.group(2)
    if tag.startswith("_"):
        return -int(tag[1:])
    return int(tag)

def _nstdb_record_id(record_name: str, snr: int) -> int:
    patient = int(record_name[:3])
    snr_code = snr if snr >= 0 else 90 + abs(snr)
    return 20_000_000 + patient * 100 + snr_code

def _afdb_record_id(record_name: str) -> int:
    return 300_000 + int(record_name)

def _mix_record_id(mit_record_id: int, snr: int) -> int:
    del snr
    return int(mit_record_id)

def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))

def load_nstdb_noise_tracks(nstdb_dir: Path) -> dict[str, np.ndarray]:
    import wfdb

    tracks: dict[str, np.ndarray] = {}
    for name in NSTDB_NOISE_TRACKS:
        path = nstdb_dir / name
        if not (nstdb_dir / f"{name}.dat").is_file():
            logger.warning("NSTDB noise track missing: %s", name)
            continue
        record = wfdb.rdrecord(str(path))
        sig = np.asarray(record.p_signal[:, 0], dtype=np.float64)
        fs = int(record.fs) if record.fs else NSTDB_FS
        tracks[name] = _resample_to_100(sig, fs)
        logger.info(
            "Loaded NSTDB noise track %s: %d samples @ 100 Hz",
            name,
            tracks[name].shape[0],
        )
    if not tracks:
        raise RuntimeError(f"No NSTDB noise tracks found in {nstdb_dir}")
    return tracks

def _sample_noise_segment(
    tracks: dict[str, np.ndarray],
    length: int,
    rng: np.random.Generator,
    *,
    split_name: str,
) -> tuple[np.ndarray, str, int]:
    if split_name not in {"train", "test"}:
        raise ValueError(f"split_name must be train or test, got {split_name!r}")
    name = str(rng.choice(list(tracks.keys())))
    track = tracks[name]
    midpoint = int(track.shape[0] // 2)
    low = 0 if split_name == "train" else midpoint
    high_exclusive = midpoint - length + 1 if split_name == "train" else track.shape[0] - length + 1
    if high_exclusive <= low:
        raise ValueError(
            f"Noise track {name} is too short for disjoint {split_name} sampling: "
            f"n={track.shape[0]}, length={length}"
        )
    start = int(rng.integers(low, high_exclusive))
    segment = track[start : start + length].astype(np.float64, copy=True)
    return segment, name, start

def mix_noise_onto_normal_windows(
    clean_set: WindowSet,
    tracks: dict[str, np.ndarray],
    *,
    split_name: str,
    fraction: float = MIX_FRACTION_OF_NORMAL,
    snr_levels: tuple[int, ...] = MIX_SNR_LEVELS_DB,
    seed: int = SEED,
    label: int = pp.LABEL_NOISE,
    clean_target: np.ndarray | None = None,
    clean_ref: np.ndarray | None = None,
    tracks_target: dict[str, np.ndarray] | None = None,
    tracks_ref: dict[str, np.ndarray] | None = None,
) -> WindowSet:
    normal_idx = np.flatnonzero(clean_set.y == pp.LABEL_NORMAL)
    if normal_idx.size == 0:
        logger.warning("No Normal windows available for noise mixing")
        return _empty_window_set()

    filtered_mix = (
        clean_target is not None
        and clean_ref is not None
        and tracks_target is not None
        and tracks_ref is not None
    )
    if any(
        x is not None for x in (clean_target, clean_ref, tracks_target, tracks_ref)
    ) and not filtered_mix:
        raise ValueError(
            "Provide all of clean_target, clean_ref, tracks_target, tracks_ref "
            "or none of them"
        )

    rng = np.random.default_rng(seed)
    n_mix = max(1, int(round(fraction * normal_idx.size)))
    chosen = rng.choice(normal_idx, size=n_mix, replace=False)

    windows: list[np.ndarray] = []
    labels: list[int] = []
    rids: list[int] = []
    starts: list[int] = []
    source_fs: list[int] = []
    noise_names: list[str] = []
    noise_starts: list[int] = []

    for idx in chosen:
        row = int(idx)
        win_len = int(clean_set.X[row].shape[0])
        noise, noise_name, noise_start = _sample_noise_segment(
            tracks, win_len, rng, split_name=split_name
        )
        snr = int(rng.choice(snr_levels))
        if filtered_mix:
            assert (
                clean_target is not None
                and clean_ref is not None
                and tracks_target is not None
                and tracks_ref is not None
            )
            sig_target = np.asarray(clean_target[row], dtype=np.float64)
            sig_ref = np.asarray(clean_ref[row], dtype=np.float64)
            noise_target = np.asarray(
                tracks_target[noise_name][noise_start : noise_start + win_len],
                dtype=np.float64,
            )
            noise_ref = np.asarray(
                tracks_ref[noise_name][noise_start : noise_start + win_len],
                dtype=np.float64,
            )
            rms_s = _rms(sig_ref)
            rms_n = _rms(noise_ref)
            alpha = rms_s / (rms_n * (10.0 ** (snr / 20.0)))
            noisy = sig_target + alpha * noise_target
        else:
            clean = np.asarray(clean_set.X[row], dtype=np.float64)
            rms_s = _rms(clean)
            rms_n = _rms(noise)
            alpha = rms_s / (rms_n * (10.0 ** (snr / 20.0)))
            noisy = clean + alpha * noise
        noisy = pp.zscore_normalize(noisy, eps=pp.ZSCORE_EPS).astype(np.float32)
        windows.append(noisy)
        labels.append(int(label))
        rids.append(_mix_record_id(int(clean_set.record_ids[row]), snr))
        starts.append(int(clean_set.window_starts[row]))
        source_fs.append(int(clean_set.fs[row]))
        noise_names.append(noise_name)
        noise_starts.append(noise_start)

    logger.info(
        "Noise-mix: %d windows from %d Normal (fraction=%.2f, SNR=%s, label=%d)",
        len(windows),
        normal_idx.size,
        fraction,
        list(snr_levels),
        int(label),
    )
    return _window_set(
        np.stack(windows, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(rids, dtype=np.int32),
        np.asarray(starts, dtype=np.int64),
        np.asarray(source_fs, dtype=np.int32),
        noise_tracks=np.asarray(noise_names, dtype="<U2"),
        noise_starts=np.asarray(noise_starts, dtype=np.int64),
        noise_fs=np.full(len(windows), pp.FS_TARGET, dtype=np.int32),
    )

def _resample_to_100(signal: np.ndarray, fs_orig: int) -> np.ndarray:
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError(f"Expected non-empty 1-D signal, got {signal.shape}")
    if fs_orig == pp.FS_TARGET:
        return np.asarray(signal, dtype=np.float64)
    from math import gcd

    g = gcd(fs_orig, pp.FS_TARGET)
    up = pp.FS_TARGET // g
    down = fs_orig // g
    return resample_poly(signal, up=up, down=down).astype(np.float64)

def _filter_burn_in(signal_100hz: np.ndarray, sos: np.ndarray) -> np.ndarray:
    filtered = sosfiltfilt(sos, signal_100hz).astype(np.float64)
    if filtered.shape[0] <= pp.BURN_IN_SAMPLES + pp.WINDOW_SAMPLES:
        raise ValueError(
            f"Signal too short after burn-in ({filtered.shape[0]} samples)"
        )
    return filtered[pp.BURN_IN_SAMPLES :]

def _segment_forced_label(
    signal: np.ndarray,
    label: int,
    *,
    label_signal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = signal.shape[0]
    if n < pp.WINDOW_SAMPLES:
        return (
            np.empty((0, pp.WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    starts = np.arange(0, n - pp.WINDOW_SAMPLES + 1, pp.STEP_SAMPLES, dtype=np.int64)
    windows: list[np.ndarray] = []
    labels: list[int] = []
    for start in starts:
        window = signal[int(start) : int(start) + pp.WINDOW_SAMPLES]
        amp_window = (
            label_signal[int(start) : int(start) + pp.WINDOW_SAMPLES]
            if label_signal is not None
            else window
        )
        if pp.is_invalid_amplitude(amp_window) and label != pp.LABEL_NOISE:
            assigned = pp.LABEL_NOISE
        else:
            assigned = label
        norm = pp.zscore_normalize(window, eps=pp.ZSCORE_EPS)
        windows.append(norm.astype(np.float32, copy=False))
        labels.append(int(assigned))
    if not windows:
        return (
            np.empty((0, pp.WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.stack(windows, axis=0),
        np.asarray(labels, dtype=np.int64),
        starts,
    )

def _afdb_aux_to_label(aux: str) -> int | None:
    token = (aux or "").strip()
    if not token:
        return None
    compact = token if token.startswith("(") else f"({token}"
    if compact.endswith(")") and len(compact) > 2:
        compact_open = compact[:-1]
    else:
        compact_open = compact
    if token in AFDB_NORMAL_RHYTHMS or compact_open in AFDB_NORMAL_RHYTHMS:
        return pp.LABEL_NORMAL
    if (
        token in AFDB_AFIB_RHYTHMS
        or compact_open in AFDB_AFIB_RHYTHMS
        or compact_open in pp.AFIB_RHYTHMS
    ):
        return pp.LABEL_AFIB
    if compact_open in AFDB_OTHER_ARRHYTHMIA or compact_open in pp.AFIB_RHYTHMS:
        return pp.LABEL_AFIB
    mapped = pp.rhythm_to_label(compact_open)
    return mapped

def process_mitbih_subset(
    raw_dir: Path,
    record_ids: set[int],
    sos: np.ndarray,
    split_name: str,
    *,
    label_sos: np.ndarray | None = None,
    ref_sos: np.ndarray | None = None,
    return_unnormalized: bool = False,
) -> WindowSet | tuple[WindowSet, np.ndarray, np.ndarray]:
    available = pp.discover_record_ids(raw_dir)
    selected = sorted(set(available) & record_ids - pp.PACEMAKER_RECORDS)
    missing = sorted(record_ids - set(available))
    if missing:
        raise FileNotFoundError(f"MIT-BIH {split_name} records missing: {missing}")
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    rid_parts: list[np.ndarray] = []
    start_parts: list[np.ndarray] = []
    fs_parts: list[np.ndarray] = []
    target_raw_parts: list[np.ndarray] = []
    ref_raw_parts: list[np.ndarray] = []
    for rid in selected:
        result = pp.process_record(
            rid,
            raw_dir,
            sos=sos,
            label_sos=label_sos,
            ref_sos=ref_sos,
            return_metadata=True,
            return_unnormalized=return_unnormalized,
        )
        if result is None:
            continue
        if return_unnormalized:
            X_rec, y_rec, starts_rec, fs_rec, target_raw, ref_raw = result  # type: ignore[misc]
        else:
            X_rec, y_rec, starts_rec, fs_rec = result  # type: ignore[misc]
            target_raw = ref_raw = None
        if X_rec.shape[0] == 0:
            continue
        X_parts.append(X_rec)
        y_parts.append(y_rec)
        rid_parts.append(np.full(y_rec.shape[0], rid, dtype=np.int32))
        start_parts.append(starts_rec)
        fs_parts.append(fs_rec)
        if return_unnormalized:
            assert target_raw is not None and ref_raw is not None
            target_raw_parts.append(target_raw)
            ref_raw_parts.append(ref_raw)
        logger.info(
            "MIT-BIH %d [%s]: %d windows",
            rid,
            split_name,
            y_rec.size,
        )
    if not X_parts:
        raise RuntimeError(f"No MIT-BIH windows for split={split_name}")
    ws = _window_set(
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(rid_parts, axis=0),
        np.concatenate(start_parts, axis=0),
        np.concatenate(fs_parts, axis=0),
    )
    if return_unnormalized:
        return (
            ws,
            np.concatenate(target_raw_parts, axis=0),
            np.concatenate(ref_raw_parts, axis=0),
        )
    return ws

def process_nstdb(
    nstdb_dir: Path,
    sos: np.ndarray,
    train_names: set[str],
    test_names: set[str],
    *,
    label_sos: np.ndarray | None = None,
) -> tuple[WindowSet, WindowSet]:
    import wfdb

    records_path = nstdb_dir / "RECORDS"
    names = [
        line.strip()
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    train_X: list[np.ndarray] = []
    train_y: list[np.ndarray] = []
    train_r: list[np.ndarray] = []
    train_starts: list[np.ndarray] = []
    train_fs: list[np.ndarray] = []
    test_X: list[np.ndarray] = []
    test_y: list[np.ndarray] = []
    test_r: list[np.ndarray] = []
    test_starts: list[np.ndarray] = []
    test_fs: list[np.ndarray] = []

    for name in names:
        snr = _parse_nstdb_snr(name)
        if snr is None or snr > NSTDB_SNR_MAX:
            continue
        rec_path = nstdb_dir / name
        if not (nstdb_dir / f"{name}.dat").is_file():
            logger.warning("NSTDB missing .dat for %s; skip", name)
            continue
        try:
            record = wfdb.rdrecord(str(rec_path))
            sig = np.asarray(record.p_signal[:, 0], dtype=np.float64)
            fs = int(record.fs) if record.fs else NSTDB_FS
            signal_100 = _resample_to_100(sig, fs)
            filtered = _filter_burn_in(signal_100, sos)
            label_filtered = (
                _filter_burn_in(signal_100, label_sos)
                if label_sos is not None
                else None
            )
            X_rec, y_rec, starts_100 = _segment_forced_label(
                filtered, pp.LABEL_NOISE, label_signal=label_filtered
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("NSTDB %s failed: %s", name, exc)
            continue
        if X_rec.shape[0] == 0:
            continue
        rid = _nstdb_record_id(name, snr)
        rids = np.full(y_rec.shape[0], rid, dtype=np.int32)
        starts_orig = np.rint(
            (starts_100 + pp.BURN_IN_SAMPLES) * fs / pp.FS_TARGET
        ).astype(np.int64)
        source_fs = np.full(y_rec.shape[0], fs, dtype=np.int32)
        logger.info("NSTDB %s SNR=%d → %d Noise windows (id=%d)", name, snr, y_rec.size, rid)
        if name in train_names:
            train_X.append(X_rec)
            train_y.append(y_rec)
            train_r.append(rids)
            train_starts.append(starts_orig)
            train_fs.append(source_fs)
        elif name in test_names:
            test_X.append(X_rec)
            test_y.append(y_rec)
            test_r.append(rids)
            test_starts.append(starts_orig)
            test_fs.append(source_fs)
        else:
            raise ValueError(f"NSTDB record {name} has no split_v2 assignment")

    def _cat(
        xs: list[np.ndarray],
        ys: list[np.ndarray],
        rs: list[np.ndarray],
        starts: list[np.ndarray],
        source_fs: list[np.ndarray],
    ) -> WindowSet:
        if not xs:
            return _empty_window_set()
        return _window_set(
            np.concatenate(xs),
            np.concatenate(ys),
            np.concatenate(rs),
            np.concatenate(starts),
            np.concatenate(source_fs),
        )

    return (
        _cat(train_X, train_y, train_r, train_starts, train_fs),
        _cat(test_X, test_y, test_r, test_starts, test_fs),
    )

def _build_afdb_timeline(
    n_samples_100: int,
    ann_samples_orig: np.ndarray,
    ann_symbols: np.ndarray,
    ann_aux: np.ndarray,
    fs_orig: int,
) -> np.ndarray:
    scale = pp.FS_TARGET / float(fs_orig)
    indices = np.clip(
        np.round(ann_samples_orig.astype(np.float64) * scale).astype(np.int64),
        0,
        max(0, n_samples_100 - 1),
    )
    labels = np.full(n_samples_100, pp.LABEL_NORMAL, dtype=np.int64)
    active = pp.LABEL_NORMAL
    order = np.argsort(indices, kind="mergesort")
    cursor = 0
    for ord_i in order:
        idx = int(indices[ord_i])
        sym = str(ann_symbols[ord_i])
        aux = str(ann_aux[ord_i]) if ann_aux is not None else ""
        if idx > cursor:
            labels[cursor:idx] = active
        if sym in {"+", '"'} or aux.startswith("(") or aux in AFDB_AFIB_RHYTHMS:
            mapped = _afdb_aux_to_label(aux)
            if mapped is not None:
                active = mapped
            labels[idx] = active
        elif sym in pp.NOISE_SYMBOLS or aux in {"~", "NOISE"}:
            labels[idx] = pp.LABEL_NOISE
        elif sym in pp.AFIB_BEATS:
            labels[idx] = pp.LABEL_AFIB
        elif sym in pp.NORMAL_BEATS:
            labels[idx] = active if active == pp.LABEL_AFIB else pp.LABEL_NORMAL
        else:
            labels[idx] = active
        cursor = idx + 1
    if cursor < n_samples_100:
        labels[cursor:] = active
    return labels

def process_afdb(
    afdb_dir: Path,
    sos: np.ndarray,
    train_names: set[str],
    test_names: set[str],
    *,
    label_sos: np.ndarray | None = None,
) -> tuple[WindowSet, WindowSet]:
    import wfdb

    records_path = afdb_dir / "RECORDS"
    names = [
        line.strip()
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    per_record: list[
        tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []

    for name in names:
        if name in AFDB_SKIP:
            logger.info("AFDB skip unavailable record %s", name)
            continue
        if not (afdb_dir / f"{name}.dat").is_file():
            logger.warning("AFDB missing .dat for %s; skip", name)
            continue
        try:
            record = wfdb.rdrecord(str(afdb_dir / name))
            sig = np.asarray(record.p_signal[:, 0], dtype=np.float64)
            if not np.isfinite(sig).all():
                if float(np.isfinite(sig).mean()) < 0.9:
                    logger.warning("AFDB %s too many NaNs; skip", name)
                    continue
                sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
            fs = int(record.fs) if record.fs else AFDB_FS
            max_samples_orig = int(AFDB_MAX_SECONDS * fs)
            if sig.shape[0] > max_samples_orig:
                sig = sig[:max_samples_orig]
            signal_100 = _resample_to_100(sig, fs)

            ann = wfdb.rdann(str(afdb_dir / name), "atr")
            ann_samples = np.asarray(ann.sample, dtype=np.int64)
            keep = ann_samples < sig.shape[0]
            ann_samples = ann_samples[keep]
            aux_raw = list(ann.aux_note or [])
            if len(aux_raw) == len(ann.sample):
                aux_raw = [aux_raw[i] for i, k in enumerate(keep) if k]
            else:
                aux_raw = [""] * len(ann_samples)
            aux = np.asarray(
                [
                    a.decode() if isinstance(a, (bytes, bytearray)) else str(a)
                    for a in aux_raw
                ],
                dtype=object,
            )
            symbols = np.asarray(ann.symbol, dtype=object)[keep]
            sample_labels = _build_afdb_timeline(
                n_samples_100=signal_100.shape[0],
                ann_samples_orig=ann_samples,
                ann_symbols=symbols,
                ann_aux=aux,
                fs_orig=fs,
            )

            filtered_full = sosfiltfilt(sos, signal_100).astype(np.float64)
            label_full = (
                sosfiltfilt(label_sos, signal_100).astype(np.float64)
                if label_sos is not None
                else None
            )
            if filtered_full.shape[0] <= pp.BURN_IN_SAMPLES + pp.WINDOW_SAMPLES:
                logger.warning("AFDB %s too short after burn-in", name)
                continue
            filtered = filtered_full[pp.BURN_IN_SAMPLES :]
            label_trimmed = (
                label_full[pp.BURN_IN_SAMPLES :] if label_full is not None else None
            )
            sample_labels = sample_labels[pp.BURN_IN_SAMPLES :]
            X_rec, y_rec, starts_100 = pp.segment_and_label_with_starts(
                filtered, sample_labels, label_signal=label_trimmed
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("AFDB %s failed: %s", name, exc)
            continue

        if X_rec.shape[0] == 0:
            logger.warning("AFDB %s produced zero windows", name)
            continue
        rid = _afdb_record_id(name)
        starts_orig = np.rint(
            (starts_100 + pp.BURN_IN_SAMPLES) * fs / pp.FS_TARGET
        ).astype(np.int64)
        source_fs = np.full(y_rec.shape[0], fs, dtype=np.int32)
        logger.info(
            "AFDB %s → %d windows (id=%d) N=%d A=%d Noise=%d",
            name,
            y_rec.size,
            rid,
            int(np.sum(y_rec == pp.LABEL_NORMAL)),
            int(np.sum(y_rec == pp.LABEL_AFIB)),
            int(np.sum(y_rec == pp.LABEL_NOISE)),
        )
        per_record.append(
            (name, rid, X_rec, y_rec, starts_orig, source_fs)
        )

    if len(per_record) < 2:
        raise RuntimeError(f"Need >=2 AFDB records with windows, got {len(per_record)}")

    produced_names = {item[0] for item in per_record}
    expected_names = train_names | test_names
    missing = sorted(expected_names - produced_names)
    unexpected = sorted(produced_names - expected_names)
    if missing or unexpected:
        raise RuntimeError(
            f"AFDB split/data mismatch: missing={missing}, unexpected={unexpected}"
        )

    def _gather(selected_names: set[str]) -> WindowSet:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        rs: list[np.ndarray] = []
        starts: list[np.ndarray] = []
        source_fs: list[np.ndarray] = []
        for name, rid, X_rec, y_rec, starts_rec, fs_rec in per_record:
            if name not in selected_names:
                continue
            xs.append(X_rec)
            ys.append(y_rec)
            rs.append(np.full(y_rec.shape[0], rid, dtype=np.int32))
            starts.append(starts_rec)
            source_fs.append(fs_rec)
        return _window_set(
            np.concatenate(xs),
            np.concatenate(ys),
            np.concatenate(rs),
            np.concatenate(starts),
            np.concatenate(source_fs),
        )

    train = _gather(train_names)
    test = _gather(test_names)
    logger.info(
        "AFDB split: train records=%d windows=%d | test records=%d windows=%d",
        len(train_names),
        train.X.shape[0],
        len(test_names),
        test.X.shape[0],
    )
    return train, test

def _merge(
    parts: list[WindowSet],
) -> WindowSet:
    nonempty = [part for part in parts if part.X.size]
    if not nonempty:
        raise RuntimeError("No windows to merge")
    return WindowSet(
        *(
            np.concatenate([getattr(part, field) for part in nonempty])
            for field in (
                "X",
                "y",
                "record_ids",
                "window_starts",
                "fs",
                "noise_tracks",
                "noise_starts",
                "noise_fs",
            )
        )
    )

def _save_npz(
    path: Path,
    windows: WindowSet,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        X=windows.X,
        y=windows.y,
        record_ids=windows.record_ids,
        window_starts=windows.window_starts,
        fs=windows.fs,
        noise_tracks=windows.noise_tracks,
        noise_starts=windows.noise_starts,
        noise_fs=windows.noise_fs,
    )
    logger.info("Wrote %s", path)
    pp.print_dataset_summary(windows.X, windows.y, windows.record_ids)

def build_extended_datasets(
    raw_dir: Path,
    nstdb_dir: Path,
    afdb_dir: Path,
    split_config: Path,
    train_out: Path,
    test_out: Path,
    *,
    f_high: float = pp.F_HIGH,
) -> None:
    split = load_split_config(split_config)
    train_records = split["train"]
    test_records = split["test"]
    assert isinstance(train_records, dict)
    assert isinstance(test_records, dict)

    logger.info(
        "Building extended datasets with f_high=%.2f Hz (label_ref=%.2f Hz, snr_ref=%.2f Hz)",
        f_high,
        LABEL_REF_F_HIGH,
        SNR_REF_F_HIGH,
    )
    sos = design_bandpass_sos(
        fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=f_high
    )
    label_sos = design_bandpass_sos(
        fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=LABEL_REF_F_HIGH
    )
    ref_sos = design_bandpass_sos(
        fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=SNR_REF_F_HIGH
    )

    logger.info("=== MIT-BIH split_v2 ===")
    mit_train, mit_train_target, mit_train_ref = process_mitbih_subset(  # type: ignore[misc]
        raw_dir,
        {int(x) for x in train_records["MIT-BIH"]},
        sos,
        "train",
        label_sos=label_sos,
        ref_sos=ref_sos,
        return_unnormalized=True,
    )
    mit_test, mit_test_target, mit_test_ref = process_mitbih_subset(  # type: ignore[misc]
        raw_dir,
        {int(x) for x in test_records["MIT-BIH"]},
        sos,
        "test",
        label_sos=label_sos,
        ref_sos=ref_sos,
        return_unnormalized=True,
    )

    logger.info("=== NSTDB ECG records ===")
    nst_train, nst_test = process_nstdb(
        nstdb_dir,
        sos,
        train_records["NSTDB"],
        test_records["NSTDB"],
        label_sos=label_sos,
    )

    logger.info("=== NSTDB noise tracks (bw/em/ma) mix (band-matched, SNR ref 0.5-40 Hz) ===")
    tracks = load_nstdb_noise_tracks(nstdb_dir)
    tracks_target = {
        name: sosfiltfilt(sos, track).astype(np.float64)
        for name, track in tracks.items()
    }
    tracks_ref = {
        name: sosfiltfilt(ref_sos, track).astype(np.float64)
        for name, track in tracks.items()
    }
    mix_train = mix_noise_onto_normal_windows(
        mit_train,
        tracks,
        split_name="train",
        seed=SEED,
        clean_target=mit_train_target,
        clean_ref=mit_train_ref,
        tracks_target=tracks_target,
        tracks_ref=tracks_ref,
    )
    mix_test = mix_noise_onto_normal_windows(
        mit_test,
        tracks,
        split_name="test",
        seed=SEED + 1,
        clean_target=mit_test_target,
        clean_ref=mit_test_ref,
        tracks_target=tracks_target,
        tracks_ref=tracks_ref,
    )

    logger.info("=== NSTDB mild-noise Normal windows (kept as Normal) ===")
    mild_train = mix_noise_onto_normal_windows(
        mit_train,
        tracks,
        split_name="train",
        fraction=MILD_NOISE_FRACTION_OF_NORMAL,
        snr_levels=MILD_NOISE_SNR_LEVELS_DB,
        seed=SEED + 10,
        label=pp.LABEL_NORMAL,
        clean_target=mit_train_target,
        clean_ref=mit_train_ref,
        tracks_target=tracks_target,
        tracks_ref=tracks_ref,
    )
    mild_test = mix_noise_onto_normal_windows(
        mit_test,
        tracks,
        split_name="test",
        fraction=MILD_NOISE_FRACTION_OF_NORMAL,
        snr_levels=MILD_NOISE_SNR_LEVELS_DB,
        seed=SEED + 11,
        label=pp.LABEL_NORMAL,
        clean_target=mit_test_target,
        clean_ref=mit_test_ref,
        tracks_target=tracks_target,
        tracks_ref=tracks_ref,
    )

    logger.info("=== AFDB ===")
    af_train, af_test = process_afdb(
        afdb_dir,
        sos,
        train_records["AFDB"],
        test_records["AFDB"],
        label_sos=label_sos,
    )

    train = _merge([mit_train, nst_train, af_train, mix_train, mild_train])
    test = _merge([mit_test, nst_test, af_test, mix_test, mild_test])

    rng = np.random.default_rng(SEED)
    train = train.take(rng.permutation(train.X.shape[0]))
    test = test.take(rng.permutation(test.X.shape[0]))

    print("\n=== TRAIN EXT ===")
    _save_npz(train_out, train)
    print("\n=== TEST EXT ===")
    _save_npz(test_out, test)

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare extended MIT-BIH + NSTDB + AFDB window datasets."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--nstdb-dir", type=Path, default=DEFAULT_NSTDB_DIR)
    parser.add_argument("--afdb-dir", type=Path, default=DEFAULT_AFDB_DIR)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN_OUT)
    parser.add_argument("--test-out", type=Path, default=DEFAULT_TEST_OUT)
    parser.add_argument(
        "--f-high",
        type=float,
        default=pp.F_HIGH,
        help=f"Upper bandpass cutoff frequency in Hz (default: {pp.F_HIGH})",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    build_extended_datasets(
        raw_dir=args.raw_dir,
        nstdb_dir=args.nstdb_dir,
        afdb_dir=args.afdb_dir,
        split_config=args.split_config,
        train_out=args.train_out,
        test_out=args.test_out,
        f_high=args.f_high,
    )

if __name__ == "__main__":
    main()
