"""Evaluate the frozen final checkpoint with and without leaked patient groups.

Inference is performed exactly once. Metrics are then recomputed from the
persisted per-window Parquet file, never by running the model again.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from audit_split import decode_record, load_labels_and_records, patient_groups
from evaluate_and_export import load_checkpoint
from train import ECGDataset, evaluate, load_npz_dataset, predict_with_thresholds, set_seed

ROOT: Final[Path] = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT: Final[Path] = ROOT / "models" / "model_best.pt"
DEFAULT_TRAIN_NPZ: Final[Path] = ROOT / "data" / "processed" / "dataset_train_ext_v3.npz"
DEFAULT_TEST_NPZ: Final[Path] = ROOT / "data" / "processed" / "dataset_test_ext_v3.npz"
DEFAULT_OUT_DIR: Final[Path] = ROOT / "results_new" / "split_audit"
CLASS_COLUMNS: Final[tuple[str, str, str]] = ("p_normal", "p_arr", "p_noise")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def surrogate_window_starts(record_ids: np.ndarray) -> np.ndarray:
    """Return occurrence index per record; legacy shuffled NPZ has no true time."""
    seen: dict[int, int] = {}
    starts = np.empty(record_ids.size, dtype=np.int64)
    for i, rid_raw in enumerate(record_ids):
        rid = int(rid_raw)
        starts[i] = seen.get(rid, 0)
        seen[rid] = int(starts[i]) + 1
    return starts


def run_inference(
    checkpoint: Path,
    test_npz: Path,
    predictions_path: Path,
    *,
    batch_size: int,
    seed: int,
    cpu: bool,
) -> tuple[float, float, str]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    model, tau, noise_threshold = load_checkpoint(checkpoint, device)
    X, y, record_ids = load_npz_dataset(test_npz)
    loader = DataLoader(
        ECGDataset(X, y, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    out = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    probabilities = np.asarray(out["y_prob"], dtype=np.float32)
    if not np.array_equal(out["y_true"], y):
        raise RuntimeError("Inference order no longer matches the persisted test NPZ")

    frame = pd.DataFrame(
        {
            "record_id": record_ids.astype(np.int64),
            "patient_group": [decode_record(int(rid)).patient_group for rid in record_ids],
            # Surrogate only: ext_v3 was globally shuffled and has no original start index.
            "window_start": surrogate_window_starts(record_ids),
            "y_true": y.astype(np.int8),
            "p_normal": probabilities[:, 0],
            "p_arr": probabilities[:, 1],
            "p_noise": probabilities[:, 2],
        }
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(predictions_path, index=False)
    return tau, noise_threshold, str(device)


def metric_row(
    frame: pd.DataFrame,
    *,
    scenario: str,
    excluded_groups: list[str],
    tau: float,
    noise_threshold: float,
    predictions_path: Path,
) -> dict[str, object]:
    y_true = frame["y_true"].to_numpy(dtype=np.int64)
    y_prob = frame[list(CLASS_COLUMNS)].to_numpy(dtype=np.float64)
    y_pred = predict_with_thresholds(
        y_prob, tau=tau, noise_threshold=noise_threshold
    )
    _, recall, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    auc_per_class: list[float] = []
    for class_index in range(3):
        binary_true = (y_true == class_index).astype(np.int8)
        auc_per_class.append(float(roc_auc_score(binary_true, y_prob[:, class_index])))

    return {
        "scenario": scenario,
        "source_predictions": predictions_path.as_posix(),
        "n_windows": int(frame.shape[0]),
        "excluded_patient_groups": ";".join(excluded_groups),
        "tau_arrhythmia": tau,
        "tau_noise": noise_threshold,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_normal": float(recall[0]),
        "recall_arrhythmia": float(recall[1]),
        "recall_noise": float(recall[2]),
        "support_normal": int(support[0]),
        "support_arrhythmia": int(support[1]),
        "support_noise": int(support[2]),
        "auc_normal": auc_per_class[0],
        "auc_arrhythmia": auc_per_class[1],
        "auc_noise": auc_per_class[2],
        "auc_macro": float(np.mean(auc_per_class)),
    }


def metrics_from_predictions(
    predictions_path: Path,
    train_npz: Path,
    sensitivity_path: Path,
    *,
    tau: float,
    noise_threshold: float,
) -> list[dict[str, object]]:
    frame = pd.read_parquet(predictions_path)
    _, train_ids = load_labels_and_records(train_npz)
    leaked_groups = sorted(
        patient_groups(train_ids)
        & set(frame["patient_group"].astype(str).unique().tolist())
    )
    clean = frame.loc[~frame["patient_group"].astype(str).isin(leaked_groups)].copy()
    rows = [
        metric_row(
            frame,
            scenario="full_test",
            excluded_groups=[],
            tau=tau,
            noise_threshold=noise_threshold,
            predictions_path=predictions_path,
        ),
        metric_row(
            clean,
            scenario="without_overlapping_patient_groups",
            excluded_groups=leaked_groups,
            tau=tau,
            noise_threshold=noise_threshold,
            predictions_path=predictions_path,
        ),
    ]
    with sensitivity_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--train-npz", type=Path, default=DEFAULT_TRAIN_NPZ)
    parser.add_argument("--test-npz", type=Path, default=DEFAULT_TEST_NPZ)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    predictions_path = args.out_dir / "preds_full.parquet"
    sensitivity_path = args.out_dir / "sensitivity.csv"
    tau, noise_threshold, device = run_inference(
        args.checkpoint,
        args.test_npz,
        predictions_path,
        batch_size=args.batch_size,
        seed=args.seed,
        cpu=args.cpu,
    )
    rows = metrics_from_predictions(
        predictions_path,
        args.train_npz,
        sensitivity_path,
        tau=tau,
        noise_threshold=noise_threshold,
    )
    provenance = {
        "seed": args.seed,
        "device": device,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "train_npz": str(args.train_npz),
        "train_npz_sha256": sha256(args.train_npz),
        "test_npz": str(args.test_npz),
        "test_npz_sha256": sha256(args.test_npz),
        "predictions": str(predictions_path),
        "predictions_sha256": sha256(predictions_path),
        "sensitivity_csv": str(sensitivity_path),
        "tau_arrhythmia": tau,
        "tau_noise": noise_threshold,
        "window_start_semantics": (
            "0-based occurrence index within record_id in the globally shuffled "
            "legacy NPZ; not original signal time"
        ),
        "rows": rows,
    }
    provenance_path = args.out_dir / "sensitivity_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {predictions_path}")
    print(f"Wrote {sensitivity_path}")
    print(f"Wrote {provenance_path}")


if __name__ == "__main__":
    main()
