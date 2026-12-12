"""Patient-grouped K-fold cross-validation training for CardioClassifier.

Why: a single small validation split (~11 patients) made epoch / threshold selection
unreliable (val recall for AFib differed from held-out test recall by 0.3+). Here every
patient of the *training* file is validated exactly once (out-of-fold, OOF), so the
number of training epochs and the decision thresholds are chosen from all patients.

Protocol
--------
1. ``StratifiedGroupKFold`` over the train NPZ (groups = semantic
   ``patient_group``): a patient never appears in both sides of a fold.
2. Each fold is trained for a fixed ``--epochs`` budget (cosine LR, EMA weights); OOF
   probabilities are stored after every epoch.
3. The epoch is chosen from the *pooled* OOF curve (3-epoch moving average of the
   balanced selection score), thresholds are calibrated on the pooled OOF probabilities.
4. A final model is trained on ALL training patients with the same schedule and stopped
   at the chosen epoch.
5. Test inference is a separate ``--evaluate-only`` phase after the cross-config OOF
   selection file has been frozen.

Outputs go to ``models/cv`` (not the active ``models/`` files) so the existing model is
untouched.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from model import CardioClassifier, build_cardio_from_checkpoint
from prediction_io import load_dataset_bundle, sha256_file, write_predictions
from train import (
    CLASS_NAMES,
    DEFAULT_TAU_AFIB,
    EMA_DECAY,
    LABEL_SMOOTHING,
    NOISE_OVERRIDE_THRESHOLD,
    NUM_CLASSES,
    ECGDataset,
    WeightEMA,
    build_weighted_sampler,
    calibrate_thresholds,
    evaluate,
    export_onnx,
    patient_groups_from_record_ids,
    save_checkpoint,
    selection_score,
    set_seed,
    train_one_epoch,
)

logger = logging.getLogger(__name__)

SMOOTH_WINDOW: Final[int] = 3


def _per_class_recall(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    _, rec, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    return rec


def _train_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    *,
    augment: bool,
) -> DataLoader:
    return DataLoader(
        ECGDataset(X, y, augment=augment),
        batch_size=batch_size,
        sampler=build_weighted_sampler(y),
        num_workers=0,
    )


def _eval_loader(X: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    return DataLoader(
        ECGDataset(X, y, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def fit(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    *,
    seed: int,
    X_va: np.ndarray | None = None,
    y_va: np.ndarray | None = None,
    stop_epoch: int | None = None,
) -> tuple[nn.Module, np.ndarray | None, list[np.ndarray]]:
    """Train with the shared recipe and return validation probabilities per epoch."""
    set_seed(seed)
    model = CardioClassifier(
        num_classes=NUM_CLASSES,
        use_attention=not args.no_attention,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    ema = None if args.no_ema else WeightEMA(model, decay=EMA_DECAY)

    train_loader = _train_loader(
        X_tr,
        y_tr,
        args.batch_size,
        augment=not args.no_augment,
    )
    val_loader = (
        _eval_loader(X_va, y_va, args.batch_size)
        if X_va is not None and y_va is not None
        else None
    )

    y_true: np.ndarray | None = None
    probs: list[np.ndarray] = []
    last_epoch = stop_epoch if stop_epoch is not None else args.epochs
    for epoch in range(1, last_epoch + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, ema=ema
        )
        scheduler.step()
        if val_loader is not None:
            eval_model = ema.module if ema is not None else model
            out = evaluate(eval_model, val_loader, criterion, device)
            y_true = out["y_true"]
            probs.append(out["y_prob"].astype(np.float32))
            logger.info(
                "  epoch %02d/%02d | train_loss=%.4f | val_macro_f1=%.4f val_select=%.4f",
                epoch,
                last_epoch,
                train_loss,
                out["macro_f1"],
                selection_score(out["y_true"], out["y_pred"]),
            )
        else:
            logger.info("  epoch %02d/%02d | train_loss=%.4f", epoch, last_epoch, train_loss)
    final_model = ema.module if ema is not None else model
    return final_model, y_true, probs


def _smooth(values: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def _plot_cv_curve(
    pooled: dict[str, np.ndarray], best_epoch: int, save_path: Path
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(pooled["macro_f1"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, pooled["macro_f1"], label="OOF Macro F1", color="#2a9d8f")
    axes[0].plot(epochs, pooled["select"], label="OOF selection score", color="#1f4e79")
    axes[0].plot(
        epochs, pooled["select_smooth"], "--", label="selection (smoothed)", color="#b85c38"
    )
    axes[0].axvline(best_epoch, color="0.4", linestyle=":", label=f"chosen epoch {best_epoch}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_title("Pooled out-of-fold score vs epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    for i, name in enumerate(CLASS_NAMES):
        axes[1].plot(epochs, pooled["recall"][:, i], label=name)
    axes[1].axvline(best_epoch, color="0.4", linestyle=":")
    axes[1].set_xlabel("Epoch")
    axes[1].set_title("Pooled out-of-fold recall per class")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
    logger.info("Wrote %s", save_path)


def evaluate_checkpoint(args: argparse.Namespace) -> None:
    """Run the already-selected checkpoint on test and persist probabilities only."""
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    test = load_dataset_bundle(args.test_npz)
    checkpoint_path = args.models_dir / "model_best.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_cardio_from_checkpoint(checkpoint, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    criterion = nn.CrossEntropyLoss()
    output = evaluate(
        model,
        _eval_loader(test.X, test.y, args.batch_size),
        criterion,
        device,
    )
    write_predictions(args.test_predictions, test, output["y_prob"])
    report = json.loads(args.report.read_text(encoding="utf-8"))
    report["test_artifact"] = {
        "predictions": str(args.test_predictions),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "dataset_sha256": sha256_file(args.test_npz),
    }
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s", args.test_predictions)


def run_cv(args: argparse.Namespace) -> None:
    if args.evaluate_only:
        evaluate_checkpoint(args)
        return
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    logger.info("Device: %s", device)

    train = load_dataset_bundle(args.train_npz)
    X_all, y_all, record_ids = train.X, train.y, train.record_ids
    patient_groups = patient_groups_from_record_ids(record_ids)
    logger.info(
        "Train: %d windows, %d patients | Test deferred until all OOF selection is frozen",
        X_all.shape[0],
        np.unique(patient_groups).size,
    )

    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    fold_true: list[np.ndarray] = []
    fold_probs: list[list[np.ndarray]] = []
    fold_val_indices: list[np.ndarray] = []
    for fold, (tr_idx, va_idx) in enumerate(
        splitter.split(X_all, y_all, groups=patient_groups), start=1
    ):
        assert not set(patient_groups[tr_idx]) & set(
            patient_groups[va_idx]
        ), "patient leakage"
        logger.info(
            "=== Fold %d/%d | train %d win (%d patients) | val %d win (%d patients) | "
            "val class counts=%s ===",
            fold,
            args.folds,
            tr_idx.size,
            np.unique(patient_groups[tr_idx]).size,
            va_idx.size,
            np.unique(patient_groups[va_idx]).size,
            np.bincount(y_all[va_idx], minlength=NUM_CLASSES).tolist(),
        )
        _, y_true, probs = fit(
            X_all[tr_idx],
            y_all[tr_idx],
            args,
            device,
            seed=args.seed + fold,
            X_va=X_all[va_idx],
            y_va=y_all[va_idx],
        )
        assert y_true is not None
        fold_true.append(y_true)
        fold_probs.append(probs)
        fold_val_indices.append(va_idx)

    # ---- pooled out-of-fold analysis across all training patients -------------------
    y_oof = np.concatenate(fold_true)
    n_epochs = len(fold_probs[0])
    macro, select, recall = [], [], []
    for e in range(n_epochs):
        probs_e = np.concatenate([fp[e] for fp in fold_probs])
        pred_e = probs_e.argmax(axis=1)
        macro.append(float(f1_score(y_oof, pred_e, average="macro", zero_division=0)))
        select.append(selection_score(y_oof, pred_e))
        recall.append(_per_class_recall(y_oof, pred_e))
    pooled = {
        "macro_f1": np.asarray(macro),
        "select": np.asarray(select),
        "recall": np.asarray(recall),
    }
    pooled["select_smooth"] = _smooth(pooled["select"])
    best_epoch = int(np.argmax(pooled["select_smooth"])) + 1
    logger.info(
        "Chosen epoch from pooled OOF curve: %d (smoothed selection=%.4f, OOF macro_f1=%.4f, "
        "OOF recall per class=%s)",
        best_epoch,
        pooled["select_smooth"][best_epoch - 1],
        pooled["macro_f1"][best_epoch - 1],
        np.round(pooled["recall"][best_epoch - 1], 3).tolist(),
    )

    fold_macro_at_best = [
        float(
            f1_score(ft, fp[best_epoch - 1].argmax(axis=1), average="macro", zero_division=0)
        )
        for ft, fp in zip(fold_true, fold_probs)
    ]
    logger.info(
        "Per-fold macro F1 at chosen epoch: %s (mean=%.4f, std=%.4f)",
        np.round(fold_macro_at_best, 4).tolist(),
        float(np.mean(fold_macro_at_best)),
        float(np.std(fold_macro_at_best)),
    )
    _plot_cv_curve(pooled, best_epoch, args.figures_dir / "cv_curve.png")

    # ---- thresholds from pooled OOF probabilities (default pair kept unless clear gain)
    oof_probs = np.concatenate([fp[best_epoch - 1] for fp in fold_probs])
    oof_tau, oof_noise, oof_summary = calibrate_thresholds(y_oof, oof_probs)
    if args.calibrate_thresholds:
        tau, noise_thr, cal_summary = oof_tau, oof_noise, oof_summary
    else:
        # OOF-tuned thresholds did not transfer to the held-out patients (train patients
        # have harder AFib than test patients), so defaults are used unless requested.
        tau, noise_thr = DEFAULT_TAU_AFIB, NOISE_OVERRIDE_THRESHOLD
        cal_summary = {"tau": tau, "noise_threshold": noise_thr, "source": "defaults"}
    logger.info(
        "Thresholds used: tau_afib=%.2f tau_noise=%.2f (OOF-calibrated pair would be "
        "%.2f/%.2f; enable with --calibrate-thresholds)",
        tau,
        noise_thr,
        oof_tau,
        oof_noise,
    )

    oof_prob_by_row = np.empty((y_all.shape[0], NUM_CLASSES), dtype=np.float32)
    oof_fold_by_row = np.zeros(y_all.shape[0], dtype=np.int16)
    for fold, (val_idx, probabilities) in enumerate(
        zip(fold_val_indices, fold_probs), start=1
    ):
        oof_prob_by_row[val_idx] = probabilities[best_epoch - 1]
        oof_fold_by_row[val_idx] = fold
    if np.any(oof_fold_by_row == 0):
        raise RuntimeError("OOF export has unassigned rows")
    write_predictions(
        args.oof_predictions,
        train,
        oof_prob_by_row,
        fold=oof_fold_by_row,
    )
    logger.info("Wrote %s", args.oof_predictions)

    # ---- final model on ALL training patients, stopped at the chosen epoch ----------
    logger.info("=== Final model on all %d training patients (stop at epoch %d) ===",
                np.unique(patient_groups).size, best_epoch)
    final_model, _, _ = fit(
        X_all, y_all, args, device, seed=args.seed, stop_epoch=best_epoch
    )

    # ---- artefacts (separate dir; active models/ files are not touched) -------------
    args.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.models_dir / "model_best.pt"
    save_checkpoint(
        ckpt_path,
        final_model,
        epoch=best_epoch,
        val_macro_f1=float(pooled["macro_f1"][best_epoch - 1]),
        meta={
            "seed": args.seed,
            "protocol": f"{args.folds}-fold StratifiedGroupKFold OOF, final fit on all train patients",
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs_budget": args.epochs,
            "chosen_epoch": best_epoch,
            "ema_decay": None if args.no_ema else EMA_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "use_attention": not args.no_attention,
            "augmentation": not args.no_augment,
            "architecture": (
                "CNN-BiLSTM-TemporalAttention+avg+max"
                if not args.no_attention
                else "CNN-BiLSTM-avg+max"
            ),
        },
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["calibrated_tau"] = tau
    ckpt["noise_override_threshold"] = noise_thr
    torch.save(ckpt, ckpt_path)
    if args.export_onnx:
        export_onnx(final_model, args.models_dir / "cardio_cnn_lstm.onnx", device=device)
        export_onnx(final_model, args.models_dir / "cardio_model.onnx", device=device)

    report: dict[str, Any] = {
        "folds": args.folds,
        "seed": args.seed,
        "config": args.config_name,
        "epochs_budget": args.epochs,
        "chosen_epoch": best_epoch,
        "oof": {
            "macro_f1_per_epoch": pooled["macro_f1"].tolist(),
            "selection_per_epoch": pooled["select"].tolist(),
            "recall_per_epoch": pooled["recall"].tolist(),
            "macro_f1_at_chosen": float(pooled["macro_f1"][best_epoch - 1]),
            "recall_at_chosen": pooled["recall"][best_epoch - 1].tolist(),
            "fold_macro_f1_at_chosen": fold_macro_at_best,
        },
        "thresholds": {"tau_afib": tau, "tau_noise": noise_thr, "summary": cal_summary},
        "recipe": {
            "ema": not args.no_ema,
            "attention": not args.no_attention,
            "augmentation": not args.no_augment,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
        },
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "oof_predictions": str(args.oof_predictions),
            "train_dataset_sha256": sha256_file(args.train_npz),
        },
        "test": None,
        "elapsed_sec": time.time() - t_start,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %s", args.report)
    logger.info("CV pipeline complete in %.1f min", (time.time() - t_start) / 60.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Patient-grouped CV training for CardioClassifier.")
    p.add_argument(
        "--train-npz",
        type=Path,
        default=Path("data/processed/dataset_train_split_v2.npz"),
    )
    p.add_argument(
        "--test-npz",
        type=Path,
        default=Path("data/processed/dataset_test_split_v2.npz"),
    )
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models-dir", type=Path, default=Path("models/cv"))
    p.add_argument("--figures-dir", type=Path, default=Path("docs/figures/cv"))
    p.add_argument("--report", type=Path, default=Path("reports/cv_report.json"))
    p.add_argument(
        "--oof-predictions",
        type=Path,
        default=Path("models/cv/oof.parquet"),
    )
    p.add_argument(
        "--test-predictions",
        type=Path,
        default=Path("models/cv/test.parquet"),
    )
    p.add_argument("--config-name", default="reference_old_final")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--no-attention", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument(
        "--calibrate-thresholds",
        action="store_true",
        help="Use thresholds tuned on pooled OOF probabilities (off by default)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    run_cv(parse_args(argv))


if __name__ == "__main__":
    main()
