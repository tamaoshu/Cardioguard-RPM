"""Audit true ECG window metadata and time-disjoint synthetic NSTDB noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import preprocess_data as pp
from prediction_io import sha256_file

REQUIRED_KEYS = {
    "X",
    "y",
    "record_ids",
    "window_starts",
    "fs",
    "noise_tracks",
    "noise_starts",
    "noise_fs",
}


def _dataset_summary(path: Path) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        missing = REQUIRED_KEYS - set(data.files)
        if missing:
            raise KeyError(f"{path} lacks keys: {sorted(missing)}")
        n = int(data["y"].shape[0])
        for key in REQUIRED_KEYS - {"X"}:
            if data[key].shape != (n,):
                raise ValueError(f"{path}:{key} has shape {data[key].shape}")
        if data["X"].shape != (n, pp.WINDOW_SAMPLES):
            raise ValueError(f"{path}:X has shape {data['X'].shape}")
        starts = np.asarray(data["window_starts"], dtype=np.int64)
        source_fs = np.asarray(data["fs"], dtype=np.int32)
        if np.any(starts < 0) or np.any(source_fs <= 0):
            raise ValueError(f"{path} has invalid source timing")
        return {
            "path": str(path),
            "sha256": sha256_file(path),
            "keys": sorted(data.files),
            "n_windows": n,
            "source_fs_values": sorted(int(value) for value in np.unique(source_fs)),
            "window_start_min": int(starts.min()),
            "window_start_max": int(starts.max()),
        }


def _noise_ranges(path: Path) -> dict[str, dict[str, int]]:
    with np.load(path, allow_pickle=False) as data:
        names = np.asarray(data["noise_tracks"], dtype=str)
        starts = np.asarray(data["noise_starts"], dtype=np.int64)
        result: dict[str, dict[str, int]] = {}
        for name in sorted(set(names) - {""}):
            selected = starts[names == name]
            result[name] = {
                "count": int(selected.size),
                "min_start_100hz": int(selected.min()),
                "max_start_100hz": int(selected.max()),
            }
        return result


def audit(train_path: Path, test_path: Path) -> dict[str, object]:
    train_ranges = _noise_ranges(train_path)
    test_ranges = _noise_ranges(test_path)
    tracks = sorted(set(train_ranges) | set(test_ranges))
    separation: dict[str, dict[str, object]] = {}
    for name in tracks:
        train = train_ranges[name]
        test = test_ranges[name]
        disjoint = (
            train["max_start_100hz"] + pp.WINDOW_SAMPLES
            <= test["min_start_100hz"]
        )
        separation[name] = {
            "train": train,
            "test": test,
            "minimum_gap_samples_100hz": (
                test["min_start_100hz"]
                - train["max_start_100hz"]
                - pp.WINDOW_SAMPLES
            ),
            "time_disjoint": disjoint,
        }
    return {
        "window_start_definition": (
            "sample offset from the beginning of the original source ECG record"
        ),
        "fs_definition": "sampling frequency of the original source ECG record",
        "noise_start_definition": "sample offset in the 100 Hz resampled bw/em/ma track",
        "train": _dataset_summary(train_path),
        "test": _dataset_summary(test_path),
        "noise_temporal_separation": separation,
        "all_noise_tracks_time_disjoint": all(
            bool(value["time_disjoint"]) for value in separation.values()
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/processed/dataset_train_split_v2.npz"),
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=Path("data/processed/dataset_test_split_v2.npz"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results_new/ablation/dataset_provenance.json"),
    )
    args = parser.parse_args(argv)
    payload = audit(args.train, args.test)
    if not payload["all_noise_tracks_time_disjoint"]:
        raise RuntimeError("Train/test synthetic noise ranges overlap")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
