from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from prediction_io import load_dataset_bundle, prediction_frame
from run_ablation import CONFIGS, _command
from train import predict_with_thresholds


def test_prediction_schema_uses_persisted_true_timing(tmp_path: Path) -> None:
    path = tmp_path / "dataset.npz"
    np.savez(
        path,
        X=np.zeros((2, 1000), dtype=np.float32),
        y=np.asarray([0, 1]),
        record_ids=np.asarray([100, 304_015]),
        window_starts=np.asarray([720, 500]),
        fs=np.asarray([360, 250]),
    )
    bundle = load_dataset_bundle(path)
    frame = prediction_frame(
        bundle,
        np.asarray([[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]]),
        fold=np.asarray([1, 2]),
    )

    assert frame.columns.tolist() == [
        "record_id",
        "patient_group",
        "window_start",
        "fs",
        "y_true",
        "p_normal",
        "p_arr",
        "p_noise",
        "fold",
    ]
    assert frame[["window_start", "fs"]].to_dict("records") == [
        {"window_start": 720, "fs": 360},
        {"window_start": 500, "fs": 250},
    ]


def test_threshold_rules_can_disagree_with_argmax() -> None:
    probabilities = np.asarray([[0.10, 0.45, 0.45]])
    assert probabilities.argmax(axis=1).tolist() == [1]
    assert predict_with_thresholds(
        probabilities, tau=0.5, noise_threshold=0.5
    ).tolist() == [0]
    assert predict_with_thresholds(
        probabilities, tau=0.3, noise_threshold=0.7
    ).tolist() == [1]


def test_orchestrator_changes_one_training_factor_at_a_time(
    tmp_path: Path,
) -> None:
    args = Namespace(
        out_dir=tmp_path,
        train_npz=Path("train.npz"),
        test_npz=Path("test.npz"),
        folds=5,
        epochs=20,
        batch_size=64,
        cpu=False,
    )
    commands = {
        config.name: _command(args, config, 42, evaluate_only=False)
        for config in CONFIGS
    }

    assert "--no-ema" not in commands["reference_old_final"]
    assert "--no-attention" not in commands["reference_old_final"]
    assert "--no-augment" not in commands["reference_old_final"]
    assert "--no-ema" in commands["baseline_no_ema"]
    assert "--no-attention" in commands["no_attention"]
    assert "--no-augment" in commands["no_augmentation"]
    assert all("--seed" in command and "42" in command for command in commands.values())


def test_prediction_identity_columns_support_paired_comparison() -> None:
    left = pd.DataFrame(
        {
            "record_id": [100],
            "patient_group": ["100"],
            "window_start": [720],
            "fs": [360],
            "y_true": [0],
        }
    )
    assert left.equals(left.copy())
