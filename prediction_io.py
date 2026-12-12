"""Prediction artifact I/O shared by training and post-hoc analysis."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from audit_split import decode_record

PREDICTION_COLUMNS = (
    "record_id",
    "patient_group",
    "window_start",
    "fs",
    "y_true",
    "p_normal",
    "p_arr",
    "p_noise",
)


@dataclass(frozen=True)
class DatasetBundle:
    X: np.ndarray
    y: np.ndarray
    record_ids: np.ndarray
    window_starts: np.ndarray
    fs: np.ndarray

    def take(self, indices: np.ndarray) -> "DatasetBundle":
        return DatasetBundle(
            self.X[indices],
            self.y[indices],
            self.record_ids[indices],
            self.window_starts[indices],
            self.fs[indices],
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset_bundle(path: Path, *, require_metadata: bool = True) -> DatasetBundle:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        required = {"X", "y", "record_ids"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(f"{path} lacks keys: {sorted(missing)}")
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        record_ids = np.asarray(data["record_ids"], dtype=np.int64)
        if {"window_starts", "fs"} <= set(data.files):
            window_starts = np.asarray(data["window_starts"], dtype=np.int64)
            fs = np.asarray(data["fs"], dtype=np.int32)
        elif require_metadata:
            raise KeyError(
                f"{path} lacks true window metadata; rebuild split_v2 before training"
            )
        else:
            window_starts = np.full(y.shape[0], -1, dtype=np.int64)
            fs = np.zeros(y.shape[0], dtype=np.int32)
    n = y.shape[0]
    if X.shape[0] != n or any(
        values.shape != (n,) for values in (record_ids, window_starts, fs)
    ):
        raise ValueError(f"Unaligned arrays in {path}")
    return DatasetBundle(X, y, record_ids, window_starts, fs)


def prediction_frame(
    bundle: DatasetBundle,
    probabilities: np.ndarray,
    *,
    fold: np.ndarray | None = None,
) -> pd.DataFrame:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    n = bundle.y.shape[0]
    if probabilities.shape != (n, 3):
        raise ValueError(
            f"Expected probability shape {(n, 3)}, got {probabilities.shape}"
        )
    frame = pd.DataFrame(
        {
            "record_id": bundle.record_ids.astype(np.int64),
            "patient_group": [
                decode_record(int(value)).patient_group
                for value in bundle.record_ids
            ],
            "window_start": bundle.window_starts.astype(np.int64),
            "fs": bundle.fs.astype(np.int32),
            "y_true": bundle.y.astype(np.int64),
            "p_normal": probabilities[:, 0],
            "p_arr": probabilities[:, 1],
            "p_noise": probabilities[:, 2],
        }
    )
    if fold is not None:
        fold = np.asarray(fold, dtype=np.int16)
        if fold.shape != (n,):
            raise ValueError(f"Expected fold shape {(n,)}, got {fold.shape}")
        frame["fold"] = fold
    return frame


def write_predictions(
    path: Path,
    bundle: DatasetBundle,
    probabilities: np.ndarray,
    *,
    fold: np.ndarray | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = prediction_frame(bundle, probabilities, fold=fold)
    frame.to_parquet(path, index=False)
