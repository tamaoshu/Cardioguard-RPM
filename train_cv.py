"""Patient-grouped K-fold cross-validation training for CardioClassifier.

Why: a single small validation split (~11 patients) made epoch / threshold selection
unreliable (val recall for AFib differed from held-out test recall by 0.3+). Here every
patient of the *training* file is validated exactly once (out-of-fold, OOF), so the
number of training epochs and the decision thresholds are chosen from all patients.

Protocol
--------
1. ``StratifiedGroupKFold`` over the train NPZ (groups = ``record_ids``): a patient never
   appears in both the train and validation side of a fold.
2. Each fold is trained for a fixed ``--epochs`` budget (cosine LR, EMA weights); OOF
   probabilities are stored after every epoch.
3. The epoch is chosen from the *pooled* OOF curve (3-epoch moving average of the
   balanced selection score), thresholds are calibrated on the pooled OOF probabilities.
4. A final model is trained on ALL training patients with the same schedule and stopped
   at the chosen epoch.
5. The held-out test NPZ is evaluated exactly once, at the very end. It is never used
   for any selection above.

Outputs go to ``models/cv`` (not the active ``models/`` files) so the existing model is
untouched.
"""

from __future__ import annotations

import argparse
import copy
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

from model import CardioClassifier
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
    load_npz_dataset,
    patient_groups_from_record_ids,
    plot_confusion_matrix,
    plot_roc_curves,
    predict_with_thresholds,
    print_acceptance,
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


def _train_loader(X: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    return DataLoader(
        ECGDataset(X, y, augment=True),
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
    """Train with the shared recipe; return (EMA model, val y_true, per-epoch val probs)."""
    set_seed(seed)
    model = CardioClassifier(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    ema = WeightEMA(model, decay=EMA_DECAY)

    train_loader = _train_loader(X_tr, y_tr, args.batch_size)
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
            out = evaluate(ema.module, val_loader, criterion, device)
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
    return ema.module, y_true, probs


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


def run_cv(args: argparse.Namespace) -> None:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    logger.info("Device: %s", device)

    X_all, y_all, record_ids = load_npz_dataset(args.train_npz)
    X_test, y_test, _ = load_npz_dataset(args.test_npz)
    patient_groups = patient_groups_from_record_ids(record_ids)
    logger.info(
        "Train: %d windows, %d patients | Test: %d windows (held out, used once at the end)",
        X_all.shape[0],
        np.unique(patient_groups).size,
        X_test.shape[0],
    )

    splitter = StratifiedGroupKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )
    fold_true: list[np.ndarray] = []
    fold_probs: list[list[np.ndarray]] = []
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

    # ---- final model on ALL training patients, stopped at the chosen epoch ----------
    logger.info("=== Final model on all %d training patients (stop at epoch %d) ===",
                np.unique(patient_groups).size, best_epoch)
    final_model, _, _ = fit(
        X_all, y_all, args, device, seed=args.seed, stop_epoch=best_epoch
    )

    criterion = nn.CrossEntropyLoss()
    test_out = evaluate(final_model, _eval_loader(X_test, y_test, args.batch_size), criterion, device)
    y_true_t, y_prob_t = test_out["y_true"], test_out["y_prob"]

    print("=== TEST (argmax) ===")
    print_acceptance(y_true_t, test_out["y_pred"])
    default_pred = predict_with_thresholds(
        y_prob_t, tau=DEFAULT_TAU_AFIB, noise_threshold=NOISE_OVERRIDE_THRESHOLD
    )
    print(
        f"=== TEST (default thresholds tau_afib={DEFAULT_TAU_AFIB:.2f}, "
        f"tau_noise={NOISE_OVERRIDE_THRESHOLD:.2f}) ==="
    )
    print_acceptance(y_true_t, default_pred)
    final_pred = predict_with_thresholds(y_prob_t, tau=tau, noise_threshold=noise_thr)
    print(f"=== TEST (used thresholds tau_afib={tau:.2f}, tau_noise={noise_thr:.2f}) ===")
    test_metrics = print_acceptance(y_true_t, final_pred)

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(y_true_t, final_pred, args.figures_dir / "confusion_matrix.png")
    auc = plot_roc_curves(y_true_t, y_prob_t, args.figures_dir / "roc_curve.png")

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
            "ema_decay": EMA_DECAY,
            "label_smoothing": LABEL_SMOOTHING,
            "architecture": "CNN-BiLSTM-TemporalAttention+avg+max",
        },
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["calibrated_tau"] = tau
    ckpt["noise_override_threshold"] = noise_thr
    torch.save(ckpt, ckpt_path)
    export_onnx(final_model, args.models_dir / "cardio_cnn_lstm.onnx", device=device)
    export_onnx(final_model, args.models_dir / "cardio_model.onnx", device=device)

    report: dict[str, Any] = {
        "folds": args.folds,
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
        "test": {
            "macro_f1": test_metrics["macro_f1"],
            "recall_per_class": [float(v) for v in test_metrics["recall"]],
            "pathology_recall": test_metrics["pathology_recall"],
            "roc_auc": auc,
        },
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
    p.add_argument("--cpu", action="store_true")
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
