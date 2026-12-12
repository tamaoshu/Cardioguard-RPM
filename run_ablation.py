"""Resumable runner for the unified five-seed ECG ablation protocol."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import calibrate_thresholds, selection_score

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results_new" / "ablation"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    name: str
    flags: tuple[str, ...] = ()


CONFIGS = (
    TrainingConfig("reference_old_final"),
    TrainingConfig("baseline_no_ema", ("--no-ema",)),
    TrainingConfig("no_attention", ("--no-attention",)),
    TrainingConfig("no_augmentation", ("--no-augment",)),
)


def _probabilities(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path)
    probabilities = frame[["p_normal", "p_arr", "p_noise"]].to_numpy(
        dtype=np.float64
    )
    return frame["y_true"].to_numpy(dtype=np.int64), probabilities


def _run_dir(out_dir: Path, config: str, seed: int) -> Path:
    return out_dir / "runs" / config / f"seed_{seed}"


def _command(
    args: argparse.Namespace,
    config: TrainingConfig,
    seed: int,
    *,
    evaluate_only: bool,
) -> list[str]:
    run_dir = _run_dir(args.out_dir, config.name, seed)
    command = [
        sys.executable,
        str(ROOT / "train_cv.py"),
        "--train-npz",
        str(args.train_npz),
        "--test-npz",
        str(args.test_npz),
        "--folds",
        str(args.folds),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--seed",
        str(seed),
        "--config-name",
        config.name,
        "--models-dir",
        str(run_dir),
        "--figures-dir",
        str(run_dir / "figures"),
        "--report",
        str(run_dir / "report.json"),
        "--oof-predictions",
        str(run_dir / "oof_predictions.parquet"),
        "--test-predictions",
        str(run_dir / "test_predictions.parquet"),
        *config.flags,
    ]
    if evaluate_only:
        command.append("--evaluate-only")
    if args.cpu:
        command.append("--cpu")
    return command


def _run_one(
    args: argparse.Namespace,
    config: TrainingConfig,
    seed: int,
    *,
    evaluate_only: bool,
) -> None:
    run_dir = _run_dir(args.out_dir, config.name, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / ("test_complete.json" if evaluate_only else "train_complete.json")
    required = (
        run_dir / "test_predictions.parquet"
        if evaluate_only
        else run_dir / "oof_predictions.parquet"
    )
    supporting = (
        [run_dir / "report.json"]
        if evaluate_only
        else [run_dir / "report.json", run_dir / "model_best.pt"]
    )
    if marker.is_file() and required.is_file():
        logger.info("Skip completed %s seed=%d evaluate=%s", config.name, seed, evaluate_only)
        return
    if required.is_file() and all(path.is_file() for path in supporting):
        logger.warning(
            "Recover completed artifacts without marker for %s seed=%d evaluate=%s",
            config.name,
            seed,
            evaluate_only,
        )
        marker.write_text(
            json.dumps(
                {
                    "config": config.name,
                    "seed": seed,
                    "phase": "evaluate" if evaluate_only else "train",
                    "recovered_from_complete_artifacts": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return
    command = _command(args, config, seed, evaluate_only=evaluate_only)
    log_path = run_dir / ("evaluate.log" if evaluate_only else "train.log")
    logger.info(
        "%s %s seed=%d",
        "Evaluate" if evaluate_only else "Train",
        config.name,
        seed,
    )
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND: " + subprocess.list2cmdline(command) + "\n")
        handle.flush()
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    artifacts_complete = required.is_file() and all(
        path.is_file() for path in supporting
    )
    if completed.returncode != 0 and not artifacts_complete:
        raise RuntimeError(
            f"{config.name} seed={seed} failed with {completed.returncode}; "
            f"see {log_path}"
        )
    if completed.returncode != 0:
        logger.warning(
            "%s seed=%d returned Windows status %d after writing all artifacts",
            config.name,
            seed,
            completed.returncode,
        )
    marker.write_text(
        json.dumps(
            {
                "config": config.name,
                "seed": seed,
                "phase": "evaluate" if evaluate_only else "train",
                "command": command,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def freeze_oof_selection(args: argparse.Namespace) -> dict[str, object]:
    """Choose weights by OOF argmax only, then tune final thresholds on seed 42 OOF."""
    config_scores: dict[str, dict[str, object]] = {}
    for config in CONFIGS:
        scores: list[float] = []
        for seed in args.seeds:
            path = _run_dir(args.out_dir, config.name, seed) / "oof_predictions.parquet"
            y_true, probabilities = _probabilities(path)
            scores.append(selection_score(y_true, probabilities.argmax(axis=1)))
        config_scores[config.name] = {
            "selection_per_seed": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores, ddof=1)),
            "decision_rule_for_weight_selection": "argmax",
        }

    selected_name = max(
        config_scores,
        key=lambda name: (
            float(config_scores[name]["mean"]),
            name == "reference_old_final",
        ),
    )
    canonical_seed = args.seeds[0]
    canonical_dir = _run_dir(args.out_dir, selected_name, canonical_seed)
    y_true, probabilities = _probabilities(
        canonical_dir / "oof_predictions.parquet"
    )
    tau, noise_threshold, threshold_summary = calibrate_thresholds(
        y_true, probabilities
    )

    final_dir = args.out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    source_checkpoint = canonical_dir / "model_best.pt"
    final_checkpoint = final_dir / "model_best.pt"
    shutil.copy2(source_checkpoint, final_checkpoint)
    checkpoint = torch.load(final_checkpoint, map_location="cpu", weights_only=False)
    checkpoint["calibrated_tau"] = tau
    checkpoint["noise_override_threshold"] = noise_threshold
    checkpoint.setdefault("meta", {})["selection_source"] = (
        f"OOF config mean across seeds {list(args.seeds)}; "
        f"thresholds from seed {canonical_seed} OOF"
    )
    torch.save(checkpoint, final_checkpoint)

    selection: dict[str, object] = {
        "selection_frozen_before_test_evaluation": True,
        "criterion": (
            "Highest mean OOF selection_score under argmax across seeds; "
            "selection_score=0.5*mean_recall+0.5*min_recall"
        ),
        "config_scores": config_scores,
        "selected_config": selected_name,
        "canonical_seed": canonical_seed,
        "thresholds": {
            "tau_afib": tau,
            "tau_noise": noise_threshold,
            "source": "canonical seed OOF only",
            "summary": threshold_summary,
        },
        "checkpoint": str(final_checkpoint),
        "source_checkpoint": str(source_checkpoint),
    }
    path = args.out_dir / "selection.json"
    path.write_text(
        json.dumps(selection, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Frozen OOF selection in %s", path)
    return selection


def run(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for config in CONFIGS:
        for seed in args.seeds:
            _run_one(args, config, seed, evaluate_only=False)
    freeze_oof_selection(args)
    for config in CONFIGS:
        for seed in args.seeds:
            _run_one(args, config, seed, evaluate_only=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-npz",
        type=Path,
        default=ROOT / "data" / "processed" / "dataset_train_split_v2.npz",
    )
    parser.add_argument(
        "--test-npz",
        type=Path,
        default=ROOT / "data" / "processed" / "dataset_test_split_v2.npz",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    run(parse_args(argv))


if __name__ == "__main__":
    main()
