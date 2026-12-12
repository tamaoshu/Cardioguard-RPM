from __future__ import annotations

import argparse
import json
import logging
import re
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


def load_split_config(path: Path) -> dict[str, dict[str, set[str]] | int]:
    """Load and validate source-qualified record membership from split_v2."""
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
) -> np.ndarray:
    name = str(rng.choice(list(tracks.keys())))
    track = tracks[name]
    if track.shape[0] < length:
        reps = int(np.ceil(length / track.shape[0]))
        track = np.tile(track, reps)
    start = int(rng.integers(0, track.shape[0] - length + 1))
    return track[start : start + length].astype(np.float64, copy=True)

def mix_noise_onto_normal_windows(
    X: np.ndarray,
    y: np.ndarray,
    record_ids: np.ndarray,
    tracks: dict[str, np.ndarray],
    *,
    fraction: float = MIX_FRACTION_OF_NORMAL,
    snr_levels: tuple[int, ...] = MIX_SNR_LEVELS_DB,
    seed: int = SEED,
    label: int = pp.LABEL_NOISE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal_idx = np.flatnonzero(y == pp.LABEL_NORMAL)
    if normal_idx.size == 0:
        logger.warning("No Normal windows available for noise mixing")
        return (
            np.empty((0, pp.WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int32),
        )

    rng = np.random.default_rng(seed)
    n_mix = max(1, int(round(fraction * normal_idx.size)))
    chosen = rng.choice(normal_idx, size=n_mix, replace=False)

    windows: list[np.ndarray] = []
    labels: list[int] = []
    rids: list[int] = []

    for idx in chosen:
        clean = np.asarray(X[int(idx)], dtype=np.float64)
        noise = _sample_noise_segment(tracks, clean.shape[0], rng)
        snr = int(rng.choice(snr_levels))
        rms_s = _rms(clean)
        rms_n = _rms(noise)
        alpha = rms_s / (rms_n * (10.0 ** (snr / 20.0)))
        noisy = clean + alpha * noise
        noisy = pp.zscore_normalize(noisy, eps=pp.ZSCORE_EPS).astype(np.float32)
        windows.append(noisy)
        labels.append(int(label))
        rids.append(_mix_record_id(int(record_ids[int(idx)]), snr))

    logger.info(
        "Noise-mix: %d windows from %d Normal (fraction=%.2f, SNR=%s, label=%d)",
        len(windows),
        normal_idx.size,
        fraction,
        list(snr_levels),
        int(label),
    )
    return (
        np.stack(windows, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(rids, dtype=np.int32),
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
) -> tuple[np.ndarray, np.ndarray]:
    n = signal.shape[0]
    if n < pp.WINDOW_SAMPLES:
        return (
            np.empty((0, pp.WINDOW_SAMPLES), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    starts = np.arange(0, n - pp.WINDOW_SAMPLES + 1, pp.STEP_SAMPLES, dtype=np.int64)
    windows: list[np.ndarray] = []
    labels: list[int] = []
    for start in starts:
        window = signal[int(start) : int(start) + pp.WINDOW_SAMPLES]
        if pp.is_invalid_amplitude(window) and label != pp.LABEL_NOISE:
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
        )
    return np.stack(windows, axis=0), np.asarray(labels, dtype=np.int64)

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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    available = pp.discover_record_ids(raw_dir)
    selected = sorted(set(available) & record_ids - pp.PACEMAKER_RECORDS)
    missing = sorted(record_ids - set(available))
    if missing:
        raise FileNotFoundError(f"MIT-BIH {split_name} records missing: {missing}")
    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    rid_parts: list[np.ndarray] = []
    for rid in selected:
        result = pp.process_record(rid, raw_dir, sos=sos)
        if result is None:
            continue
        X_rec, y_rec = result
        if X_rec.shape[0] == 0:
            continue
        X_parts.append(X_rec)
        y_parts.append(y_rec)
        rid_parts.append(np.full(y_rec.shape[0], rid, dtype=np.int32))
        logger.info(
            "MIT-BIH %d [%s]: %d windows",
            rid,
            split_name,
            y_rec.size,
        )
    if not X_parts:
        raise RuntimeError(f"No MIT-BIH windows for split={split_name}")
    return (
        np.concatenate(X_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.concatenate(rid_parts, axis=0),
    )

def process_nstdb(
    nstdb_dir: Path,
    sos: np.ndarray,
    train_names: set[str],
    test_names: set[str],
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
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
    test_X: list[np.ndarray] = []
    test_y: list[np.ndarray] = []
    test_r: list[np.ndarray] = []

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
            X_rec, y_rec = _segment_forced_label(filtered, pp.LABEL_NOISE)
        except Exception as exc:  # noqa: BLE001 - continue other records
            logger.error("NSTDB %s failed: %s", name, exc)
            continue
        if X_rec.shape[0] == 0:
            continue
        rid = _nstdb_record_id(name, snr)
        rids = np.full(y_rec.shape[0], rid, dtype=np.int32)
        logger.info("NSTDB %s SNR=%d → %d Noise windows (id=%d)", name, snr, y_rec.size, rid)
        if name in train_names:
            train_X.append(X_rec)
            train_y.append(y_rec)
            train_r.append(rids)
        elif name in test_names:
            test_X.append(X_rec)
            test_y.append(y_rec)
            test_r.append(rids)
        else:
            raise ValueError(f"NSTDB record {name} has no split_v2 assignment")

    def _cat(
        xs: list[np.ndarray], ys: list[np.ndarray], rs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not xs:
            return (
                np.empty((0, pp.WINDOW_SAMPLES), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int32),
            )
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)

    return _cat(train_X, train_y, train_r), _cat(test_X, test_y, test_r)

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
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    import wfdb

    records_path = afdb_dir / "RECORDS"
    names = [
        line.strip()
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    per_record: list[tuple[str, int, np.ndarray, np.ndarray]] = []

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
            if filtered_full.shape[0] <= pp.BURN_IN_SAMPLES + pp.WINDOW_SAMPLES:
                logger.warning("AFDB %s too short after burn-in", name)
                continue
            filtered = filtered_full[pp.BURN_IN_SAMPLES :]
            sample_labels = sample_labels[pp.BURN_IN_SAMPLES :]
            X_rec, y_rec = pp.segment_and_label(filtered, sample_labels)
        except Exception as exc:  # noqa: BLE001
            logger.error("AFDB %s failed: %s", name, exc)
            continue

        if X_rec.shape[0] == 0:
            logger.warning("AFDB %s produced zero windows", name)
            continue
        rid = _afdb_record_id(name)
        logger.info(
            "AFDB %s → %d windows (id=%d) N=%d A=%d Noise=%d",
            name,
            y_rec.size,
            rid,
            int(np.sum(y_rec == pp.LABEL_NORMAL)),
            int(np.sum(y_rec == pp.LABEL_AFIB)),
            int(np.sum(y_rec == pp.LABEL_NOISE)),
        )
        per_record.append((name, rid, X_rec, y_rec))

    if len(per_record) < 2:
        raise RuntimeError(f"Need >=2 AFDB records with windows, got {len(per_record)}")

    produced_names = {name for name, _, _, _ in per_record}
    expected_names = train_names | test_names
    missing = sorted(expected_names - produced_names)
    unexpected = sorted(produced_names - expected_names)
    if missing or unexpected:
        raise RuntimeError(
            f"AFDB split/data mismatch: missing={missing}, unexpected={unexpected}"
        )

    def _gather(selected_names: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        rs: list[np.ndarray] = []
        for name, rid, X_rec, y_rec in per_record:
            if name not in selected_names:
                continue
            xs.append(X_rec)
            ys.append(y_rec)
            rs.append(np.full(y_rec.shape[0], rid, dtype=np.int32))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)

    train = _gather(train_names)
    test = _gather(test_names)
    logger.info(
        "AFDB split: train records=%d windows=%d | test records=%d windows=%d",
        len(train_names),
        train[0].shape[0],
        len(test_names),
        test[0].shape[0],
    )
    return train, test

def _merge(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = [p[0] for p in parts if p[0].size]
    ys = [p[1] for p in parts if p[1].size]
    rs = [p[2] for p in parts if p[2].size]
    if not xs:
        raise RuntimeError("No windows to merge")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(rs)

def _save_npz(
    path: Path,
    X: np.ndarray,
    y: np.ndarray,
    record_ids: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y, record_ids=record_ids)
    logger.info("Wrote %s", path)
    pp.print_dataset_summary(X, y, record_ids)

def build_extended_datasets(
    raw_dir: Path,
    nstdb_dir: Path,
    afdb_dir: Path,
    split_config: Path,
    train_out: Path,
    test_out: Path,
) -> None:
    split = load_split_config(split_config)
    train_records = split["train"]
    test_records = split["test"]
    assert isinstance(train_records, dict)
    assert isinstance(test_records, dict)

    sos = design_bandpass_sos(
        fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=pp.F_HIGH
    )

    logger.info("=== MIT-BIH split_v2 ===")
    mit_train = process_mitbih_subset(
        raw_dir,
        {int(x) for x in train_records["MIT-BIH"]},
        sos,
        "train",
    )
    mit_test = process_mitbih_subset(
        raw_dir,
        {int(x) for x in test_records["MIT-BIH"]},
        sos,
        "test",
    )

    logger.info("=== NSTDB ECG records ===")
    nst_train, nst_test = process_nstdb(
        nstdb_dir,
        sos,
        train_records["NSTDB"],
        test_records["NSTDB"],
    )

    logger.info("=== NSTDB noise tracks (bw/em/ma) mix ===")
    tracks = load_nstdb_noise_tracks(nstdb_dir)
    mix_train = mix_noise_onto_normal_windows(
        mit_train[0],
        mit_train[1],
        mit_train[2],
        tracks,
        seed=SEED,
    )
    mix_test = mix_noise_onto_normal_windows(
        mit_test[0],
        mit_test[1],
        mit_test[2],
        tracks,
        seed=SEED + 1,
    )

    logger.info("=== NSTDB mild-noise Normal windows (kept as Normal) ===")
    mild_train = mix_noise_onto_normal_windows(
        mit_train[0],
        mit_train[1],
        mit_train[2],
        tracks,
        fraction=MILD_NOISE_FRACTION_OF_NORMAL,
        snr_levels=MILD_NOISE_SNR_LEVELS_DB,
        seed=SEED + 10,
        label=pp.LABEL_NORMAL,
    )
    mild_test = mix_noise_onto_normal_windows(
        mit_test[0],
        mit_test[1],
        mit_test[2],
        tracks,
        fraction=MILD_NOISE_FRACTION_OF_NORMAL,
        snr_levels=MILD_NOISE_SNR_LEVELS_DB,
        seed=SEED + 11,
        label=pp.LABEL_NORMAL,
    )

    logger.info("=== AFDB ===")
    af_train, af_test = process_afdb(
        afdb_dir,
        sos,
        train_records["AFDB"],
        test_records["AFDB"],
    )

    X_tr, y_tr, r_tr = _merge([mit_train, nst_train, af_train, mix_train, mild_train])
    X_te, y_te, r_te = _merge([mit_test, nst_test, af_test, mix_test, mild_test])

    rng = np.random.default_rng(SEED)
    perm_tr = rng.permutation(X_tr.shape[0])
    perm_te = rng.permutation(X_te.shape[0])
    X_tr, y_tr, r_tr = X_tr[perm_tr], y_tr[perm_tr], r_tr[perm_tr]
    X_te, y_te, r_te = X_te[perm_te], y_te[perm_te], r_te[perm_te]

    print("\n=== TRAIN EXT ===")
    _save_npz(train_out, X_tr, y_tr, r_tr)
    print("\n=== TEST EXT ===")
    _save_npz(test_out, X_te, y_te, r_te)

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
    )

if __name__ == "__main__":
    main()
