from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model import build_cardio_from_checkpoint
from prediction_io import load_dataset_bundle, sha256_file, write_predictions
from train import NUM_CLASSES, calibrate_thresholds, evaluate, selection_score
from train_cv import _eval_loader

logger = logging.getLogger(__name__)

DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_OUT = ROOT / "results_new" / "band"
DEFAULT_BREF_RUNS = (
    ROOT / "private" / "review-2026-12" / "results_new" / "ablation" / "runs" / "no_attention"
)


def _probabilities(path: Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_parquet(path)
    probs = frame[["p_normal", "p_arr", "p_noise"]].to_numpy(dtype=np.float64)
    return frame["y_true"].to_numpy(dtype=np.int64), probs


def _run_dir(out_dir: Path, variant: str, seed: int) -> Path:
    return out_dir / variant / "runs" / f"seed_{seed}"


def _build_command(
    *,
    train_npz: Path,
    test_npz: Path,
    run_dir: Path,
    config_name: str,
    seed: int,
    folds: int,
    epochs: int,
    batch_size: int,
    evaluate_only: bool,
    cpu: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT / "train_cv.py"),
        "--train-npz",
        str(train_npz),
        "--test-npz",
        str(test_npz),
        "--folds",
        str(folds),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--config-name",
        config_name,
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
        "--no-attention",
    ]
    if evaluate_only:
        cmd.append("--evaluate-only")
    if cpu:
        cmd.append("--cpu")
    return cmd


def _run_one(
    *,
    out_dir: Path,
    variant: str,
    train_npz: Path,
    test_npz: Path,
    seed: int,
    folds: int,
    epochs: int,
    batch_size: int,
    evaluate_only: bool,
    cpu: bool,
) -> None:
    run_dir = _run_dir(out_dir, variant, seed)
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
        logger.info("Skip completed %s seed=%d evaluate=%s", variant, seed, evaluate_only)
        return
    if required.is_file() and all(p.is_file() for p in supporting):
        logger.warning(
            "Recover completed artifacts without marker for %s seed=%d evaluate=%s",
            variant,
            seed,
            evaluate_only,
        )
        marker.write_text(
            json.dumps(
                {
                    "variant": variant,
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

    cmd = _build_command(
        train_npz=train_npz,
        test_npz=test_npz,
        run_dir=run_dir,
        config_name=f"{variant}_no_attention",
        seed=seed,
        folds=folds,
        epochs=epochs,
        batch_size=batch_size,
        evaluate_only=evaluate_only,
        cpu=cpu,
    )
    log_path = run_dir / ("evaluate.log" if evaluate_only else "train.log")
    logger.info("%s %s seed=%d", "Evaluate" if evaluate_only else "Train", variant, seed)
    t0 = time.time()
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\nCOMMAND: " + subprocess.list2cmdline(cmd) + "\n")
        handle.flush()
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.time() - t0
    artifacts_complete = required.is_file() and all(p.is_file() for p in supporting)
    if completed.returncode != 0 and not artifacts_complete:
        raise RuntimeError(
            f"{variant} seed={seed} failed with {completed.returncode}; see {log_path}"
        )
    if completed.returncode != 0:
        logger.warning(
            "%s seed=%d returned Windows status %d after writing all artifacts (%.1fs)",
            variant,
            seed,
            completed.returncode,
            elapsed,
        )
    else:
        logger.info(
            "Done %s %s seed=%d in %.1fs",
            "Evaluate" if evaluate_only else "Train",
            variant,
            seed,
            elapsed,
        )
    marker.write_text(
        json.dumps(
            {
                "variant": variant,
                "seed": seed,
                "phase": "evaluate" if evaluate_only else "train",
                "returncode": int(completed.returncode),
                "elapsed_sec": elapsed,
                "command": cmd,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def freeze_variant_selection(
    *,
    out_dir: Path,
    variant: str,
    f_high: float,
    train_npz: Path,
    seeds: list[int],
) -> dict[str, Any]:
    scores: list[float] = []
    for seed in seeds:
        path = _run_dir(out_dir, variant, seed) / "oof_predictions.parquet"
        y_true, probs = _probabilities(path)
        scores.append(selection_score(y_true, probs.argmax(axis=1)))

    canonical_seed = seeds[0]
    canonical_dir = _run_dir(out_dir, variant, canonical_seed)
    y_true, probs = _probabilities(canonical_dir / "oof_predictions.parquet")
    tau, noise_thr, cal_summary = calibrate_thresholds(y_true, probs)

    final_dir = out_dir / variant / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    source_ckpt = canonical_dir / "model_best.pt"
    final_ckpt = final_dir / "model_best.pt"
    shutil.copy2(source_ckpt, final_ckpt)
    ckpt = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    ckpt["calibrated_tau"] = tau
    ckpt["noise_override_threshold"] = noise_thr
    ckpt.setdefault("meta", {})["f_high"] = float(f_high)
    ckpt.setdefault("meta", {})["variant"] = variant
    ckpt.setdefault("meta", {})["selection_source"] = (
        f"{variant} canonical seed {canonical_seed} pooled OOF"
    )
    torch.save(ckpt, final_ckpt)

    selection = {
        "variant": variant,
        "f_high": float(f_high),
        "config": "no_attention",
        "selection_frozen_before_test_evaluation": True,
        "seeds": seeds,
        "oof_selection_score_per_seed_argmax": scores,
        "oof_selection_score_mean_argmax": float(np.mean(scores)),
        "oof_selection_score_std_argmax": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        "canonical_seed": canonical_seed,
        "thresholds": {
            "tau_afib": float(tau),
            "tau_noise": float(noise_thr),
            "source": f"seed {canonical_seed} pooled OOF only",
            "summary": cal_summary,
        },
        "train_dataset": str(train_npz),
        "train_dataset_sha256": sha256_file(train_npz),
        "checkpoint": str(final_ckpt),
        "checkpoint_sha256": sha256_file(final_ckpt),
        "source_checkpoint": str(source_ckpt),
    }
    sel_path = out_dir / variant / "selection.json"
    sel_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s (tau=%.2f, noise=%.2f)", sel_path, tau, noise_thr)
    return selection


def evaluate_bref_on_v3_f8(
    *,
    bref_runs_dir: Path,
    test_f8_npz: Path,
    out_dir: Path,
    seeds: list[int],
    batch_size: int,
    cpu: bool,
) -> None:
    target_root = out_dir / "B_ref_on_v3_f8"
    target_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu")
    test_bundle = load_dataset_bundle(test_f8_npz)
    loader: DataLoader = _eval_loader(test_bundle.X, test_bundle.y, batch_size)
    criterion = nn.CrossEntropyLoss()

    for seed in seeds:
        seed_out = target_root / f"seed_{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)
        preds_path = seed_out / "test_predictions.parquet"
        meta_path = seed_out / "eval_meta.json"
        if preds_path.is_file() and meta_path.is_file():
            logger.info("Skip completed B-ref on v3_f8 seed=%d", seed)
            continue
        ckpt_path = bref_runs_dir / f"seed_{seed}" / "model_best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing B-ref checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_cardio_from_checkpoint(ckpt, num_classes=NUM_CLASSES).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        output = evaluate(model, loader, criterion, device)
        write_predictions(preds_path, test_bundle, output["y_prob"])
        meta = {
            "variant": "B_ref_on_v3_f8",
            "seed": seed,
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "test_npz": str(test_f8_npz),
            "test_dataset_sha256": sha256_file(test_f8_npz),
            "predictions": str(preds_path),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        logger.info("Evaluated B-ref seed=%d on v3_f8 -> %s", seed, preds_path)


def run_variant(
    *,
    out_dir: Path,
    variant: str,
    f_high: float,
    train_npz: Path,
    test_npz: Path,
    seeds: list[int],
    folds: int,
    epochs: int,
    batch_size: int,
    cpu: bool,
) -> None:
    logger.info("=== Variant %s (f_high=%.1f Hz) ===", variant, f_high)
    for seed in seeds:
        _run_one(
            out_dir=out_dir,
            variant=variant,
            train_npz=train_npz,
            test_npz=test_npz,
            seed=seed,
            folds=folds,
            epochs=epochs,
            batch_size=batch_size,
            evaluate_only=False,
            cpu=cpu,
        )
    freeze_variant_selection(
        out_dir=out_dir,
        variant=variant,
        f_high=f_high,
        train_npz=train_npz,
        seeds=seeds,
    )
    for seed in seeds:
        _run_one(
            out_dir=out_dir,
            variant=variant,
            train_npz=train_npz,
            test_npz=test_npz,
            seed=seed,
            folds=folds,
            epochs=epochs,
            batch_size=batch_size,
            evaluate_only=True,
            cpu=cpu,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run B8 vs B40 wideband training experiment sequentially.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--train-f8", type=Path, default=ROOT / "data" / "processed" / "dataset_train_split_v3_f8.npz")
    p.add_argument("--test-f8", type=Path, default=ROOT / "data" / "processed" / "dataset_test_split_v3_f8.npz")
    p.add_argument("--train-f40", type=Path, default=ROOT / "data" / "processed" / "dataset_train_split_v3_f40.npz")
    p.add_argument("--test-f40", type=Path, default=ROOT / "data" / "processed" / "dataset_test_split_v3_f40.npz")
    p.add_argument("--bref-runs-dir", type=Path, default=DEFAULT_BREF_RUNS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_variant(
        out_dir=args.out_dir,
        variant="B8",
        f_high=8.0,
        train_npz=args.train_f8,
        test_npz=args.test_f8,
        seeds=args.seeds,
        folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        cpu=args.cpu,
    )
    run_variant(
        out_dir=args.out_dir,
        variant="B40",
        f_high=40.0,
        train_npz=args.train_f40,
        test_npz=args.test_f40,
        seeds=args.seeds,
        folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        cpu=args.cpu,
    )
    evaluate_bref_on_v3_f8(
        bref_runs_dir=args.bref_runs_dir,
        test_f8_npz=args.test_f8,
        out_dir=args.out_dir,
        seeds=args.seeds,
        batch_size=args.batch_size,
        cpu=args.cpu,
    )
    logger.info("Band experiment complete.")


if __name__ == "__main__":
    main()
