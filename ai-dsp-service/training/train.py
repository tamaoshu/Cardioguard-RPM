
from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from training.model_arch import WINDOW_SAMPLES, CardioClassifier
except ImportError:  # pragma: no cover - script-style execution
    from model_arch import WINDOW_SAMPLES, CardioClassifier

logger = logging.getLogger(__name__)

CLASS_NAMES: Final[tuple[str, ...]] = ("Normal", "AFib/Arrhythmia", "Noise")
NUM_CLASSES: Final[int] = 3
PATHOLOGY_CLASS: Final[int] = 1
NOISE_CLASS: Final[int] = 2
MACRO_F1_TARGET: Final[float] = 0.85
PATHOLOGY_RECALL_TARGET: Final[float] = 0.88

SAMPLER_TARGET_RATIOS: Final[tuple[float, float, float]] = (0.45, 0.35, 0.20)

CE_CLASS_WEIGHTS: Final[tuple[float, float, float]] = (1.0, 1.2, 1.8)
NOISE_OVERRIDE_THRESHOLD: Final[float] = 0.5
TAU_SEARCH_MIN: Final[float] = 0.20
TAU_SEARCH_MAX: Final[float] = 0.70
TAU_SEARCH_STEP: Final[float] = 0.02
TAU_PREFERENCE: Final[float] = 0.35

class ECGDataset(Dataset):

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        augment: bool = False,
    ) -> None:
        if X.ndim != 2 or X.shape[1] != WINDOW_SAMPLES:
            raise ValueError(
                f"Expected X shape (N, {WINDOW_SAMPLES}), got {X.shape}"
            )
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(
                f"Label length mismatch: X={X.shape[0]}, y={y.shape}"
            )
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        window = self.X[index].copy()
        if self.augment:
            window = _augment_window(window)
        x = torch.from_numpy(window).unsqueeze(0)  # (1, 1000)
        y = torch.tensor(self.y[index], dtype=torch.int64)
        return x, y

def _augment_window(window: np.ndarray) -> np.ndarray:
    out = window.astype(np.float32, copy=True)
    shift = int(np.random.randint(-50, 51))
    out = np.roll(out, shift)
    scale = float(np.random.uniform(0.85, 1.15))
    out *= scale
    noise_std = float(np.random.uniform(0.01, 0.08))
    out += np.random.normal(0.0, noise_std, size=out.shape).astype(np.float32)

    amp = float(np.random.uniform(0.02, 0.15))
    freq = float(np.random.uniform(0.1, 0.4))
    t = np.arange(out.shape[0], dtype=np.float32) / 100.0
    out += (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return out

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_npz_dataset(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with np.load(path) as data:
        required = ("X", "y", "record_ids")
        missing = [k for k in required if k not in data]
        if missing:
            raise KeyError(f"Missing keys {missing} in {path}")
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        record_ids = np.asarray(data["record_ids"], dtype=np.int32)
    if X.ndim != 2 or X.shape[1] != WINDOW_SAMPLES:
        raise ValueError(f"Unexpected X shape in {path}: {X.shape}")
    if y.shape[0] != X.shape[0] or record_ids.shape[0] != X.shape[0]:
        raise ValueError(f"Length mismatch in {path}")
    return X, y, record_ids

def build_weighted_sampler(y_train: np.ndarray) -> WeightedRandomSampler:
    class_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float64)
    class_counts = np.maximum(class_counts, 1.0)
    target_ratios = np.asarray(SAMPLER_TARGET_RATIOS, dtype=np.float64)
    class_weights = target_ratios / class_counts
    sample_weights = class_weights[y_train]
    logger.info(
        "Sampler target ratios=%s | per-class weights=%s",
        target_ratios,
        class_weights,
    )
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(y_train),
        replacement=True,
    )

def predict_with_thresholds(
    y_prob: np.ndarray,
    *,
    tau: float,
    noise_threshold: float = NOISE_OVERRIDE_THRESHOLD,
) -> np.ndarray:
    if y_prob.ndim != 2 or y_prob.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected y_prob shape (N, 3), got {y_prob.shape}")
    preds = np.zeros(y_prob.shape[0], dtype=np.int64)
    noise_mask = y_prob[:, NOISE_CLASS] >= noise_threshold
    afib_mask = (~noise_mask) & (y_prob[:, PATHOLOGY_CLASS] >= tau)
    preds[afib_mask] = PATHOLOGY_CLASS
    preds[noise_mask] = NOISE_CLASS
    return preds

def pathology_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            zero_division=0,
        )[1][PATHOLOGY_CLASS]
    )

def calibrate_afib_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    tau_min: float = TAU_SEARCH_MIN,
    tau_max: float = TAU_SEARCH_MAX,
    tau_step: float = TAU_SEARCH_STEP,
    recall_target: float = PATHOLOGY_RECALL_TARGET,
) -> tuple[float, dict[str, float]]:
    taus = np.round(
        np.arange(tau_min, tau_max + 1e-9, tau_step),
        decimals=4,
    )
    candidates: list[tuple[float, float, float]] = []

    for tau in taus:
        preds = predict_with_thresholds(y_prob, tau=float(tau))
        rec = pathology_recall(y_true, preds)
        macro = float(f1_score(y_true, preds, average="macro", zero_division=0))
        candidates.append((float(tau), rec, macro))
        logger.debug("tau=%.2f | path_rec=%.4f | macro_f1=%.4f", tau, rec, macro)

    def _prefer_tau_near_target(cands: list[tuple[float, float, float]]) -> tuple[float, float, float]:

        return min(cands, key=lambda c: (abs(c[0] - TAU_PREFERENCE), c[0]))

    meeting = [c for c in candidates if c[1] >= recall_target]
    if meeting:
        best_f1 = max(c[2] for c in meeting)
        top = [c for c in meeting if abs(c[2] - best_f1) < 1e-12]
        best = _prefer_tau_near_target(top)
        reason = (
            f"recall>={recall_target:.2f}, max Macro F1, tau nearest {TAU_PREFERENCE:.2f}"
        )
    else:
        best_rec = max(c[1] for c in candidates)
        top_rec = [c for c in candidates if abs(c[1] - best_rec) < 1e-12]
        best_f1 = max(c[2] for c in top_rec)
        top = [c for c in top_rec if abs(c[2] - best_f1) < 1e-12]
        best = _prefer_tau_near_target(top)
        reason = (
            f"max Pathology Recall (target unmet), then Macro F1, "
            f"tau nearest {TAU_PREFERENCE:.2f}"
        )

    summary = {
        "tau": best[0],
        "pathology_recall": best[1],
        "macro_f1": best[2],
    }
    logger.info(
        "Calibrated tau=%.2f | val path_rec=%.4f | val macro_f1=%.4f | rule=%s",
        best[0],
        best[1],
        best[2],
        reason,
    )
    return best[0], summary

def group_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    record_ids: np.ndarray,
    *,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, val_idx = next(splitter.split(X, y, groups=record_ids))
    logger.info(
        "Group split: train windows=%d (patients=%d) | val windows=%d (patients=%d)",
        train_idx.size,
        np.unique(record_ids[train_idx]).size,
        val_idx.size,
        np.unique(record_ids[val_idx]).size,
    )
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    y_prob: list[np.ndarray] = []

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += float(loss.item())
        n_batches += 1

        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)
        y_true.append(yb.detach().cpu().numpy())
        y_pred.append(preds.detach().cpu().numpy())
        y_prob.append(probs.detach().cpu().numpy())

    y_true_arr = np.concatenate(y_true) if y_true else np.empty((0,), dtype=np.int64)
    y_pred_arr = np.concatenate(y_pred) if y_pred else np.empty((0,), dtype=np.int64)
    y_prob_arr = (
        np.concatenate(y_prob) if y_prob else np.empty((0, NUM_CLASSES), dtype=np.float32)
    )
    macro_f1 = (
        float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))
        if y_true_arr.size
        else 0.0
    )
    avg_loss = total_loss / max(n_batches, 1)
    return {
        "loss": avg_loss,
        "y_true": y_true_arr,
        "y_pred": y_pred_arr,
        "y_prob": y_prob_arr,
        "macro_f1": macro_f1,
    }

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        n_batches += 1
    return total_loss / max(n_batches, 1)

def plot_training_curves(
    history: dict[str, list[float]],
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, history["train_loss"], label="Train loss", color="#1f4e79")
    axes[0].plot(epochs, history["val_loss"], label="Val loss", color="#b85c38")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["val_macro_f1"], label="Val Macro F1", color="#2a9d8f")
    axes[1].axhline(MACRO_F1_TARGET, color="gray", linestyle="--", linewidth=0.8, label="Target 0.85")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].set_title("Validation Macro F1")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", save_path)

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)), normalize="true")
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(CLASS_NAMES))
    disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
    ax.set_title("Normalized Confusion Matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", save_path)

def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Path,
) -> dict[str, float]:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    auc_scores: dict[str, float] = {}

    for class_idx, name in enumerate(CLASS_NAMES):
        y_bin = (y_true == class_idx).astype(np.int32)
        if y_bin.min() == y_bin.max():
            logger.warning("Skipping ROC for %s (only one class present)", name)
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, class_idx])
        score = float(auc(fpr, tpr))
        auc_scores[name] = score
        ax.plot(fpr, tpr, linewidth=1.5, label=f"{name} (AUC={score:.3f})")

    if auc_scores:
        auc_scores["macro"] = float(np.mean(list(auc_scores.values())))

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Multiclass One-vs-Rest ROC (softmax probabilities)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", save_path)
    return auc_scores

def export_onnx(
    model: nn.Module,
    onnx_path: Path,
    device: torch.device,
) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.randn(1, 1, WINDOW_SAMPLES, device=device)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    logger.info("Exported ONNX to %s", onnx_path)

    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        torch_out = model(dummy).detach().cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy.detach().cpu().numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))
    if max_diff >= 1e-4:
        logger.warning("ONNX verification max abs diff=%.6g (>= 1e-4)", max_diff)
    else:
        logger.info("ONNX verification OK | max abs diff=%.6g", max_diff)

def save_checkpoint(
    path: Path,
    model: nn.Module,
    *,
    epoch: int,
    val_macro_f1: float,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "val_macro_f1": val_macro_f1,
        "model_state_dict": model.state_dict(),
        "meta": meta,
    }
    torch.save(payload, path)
    logger.info("Saved checkpoint %s (val Macro F1=%.4f)", path, val_macro_f1)

def print_acceptance(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pathology_recall = float(recall[PATHOLOGY_CLASS])

    print("=== Test evaluation ===")
    print(classification_report(y_true, y_pred, target_names=list(CLASS_NAMES), digits=4))
    print(f"Macro F1           : {macro_f1:.4f}  (target >= {MACRO_F1_TARGET})")
    print(
        f"Pathology Recall   : {pathology_recall:.4f}  "
        f"(class {PATHOLOGY_CLASS}, target >= {PATHOLOGY_RECALL_TARGET})"
    )
    f1_ok = macro_f1 >= MACRO_F1_TARGET
    rec_ok = pathology_recall >= PATHOLOGY_RECALL_TARGET
    print(f"Acceptance Macro F1: {'PASS' if f1_ok else 'FAIL'}")
    print(f"Acceptance Path Rec: {'PASS' if rec_ok else 'FAIL'}")
    for i, name in enumerate(CLASS_NAMES):
        print(
            f"  {name}: P={precision[i]:.4f} R={recall[i]:.4f} F1={f1[i]:.4f}"
        )
    return {
        "macro_f1": macro_f1,
        "pathology_recall": pathology_recall,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

def run_training(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        logger.info(
            "Device: cuda | %s | capability=%s | torch=%s",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_capability(0),
            torch.__version__,
        )
    else:
        logger.info(
            "Device: cpu | torch=%s | cuda_available=%s",
            torch.__version__,
            torch.cuda.is_available(),
        )
        if not args.cpu and not torch.cuda.is_available():
            logger.warning(
                "CUDA is not available. Install a CUDA build of PyTorch "
                "(e.g. pip install torch --index-url https://download.pytorch.org/whl/cu128)."
            )

    X_all, y_all, record_ids = load_npz_dataset(args.train_npz)
    X_train, y_train, X_val, y_val = group_train_val_split(
        X_all, y_all, record_ids, test_size=args.val_size, random_state=args.seed
    )
    X_test, y_test, _ = load_npz_dataset(args.test_npz)

    train_dataset = ECGDataset(X_train, y_train, augment=True)
    sampler = build_weighted_sampler(y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
    )
    val_loader = DataLoader(
        ECGDataset(X_val, y_val, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        ECGDataset(X_test, y_test, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = CardioClassifier(num_classes=NUM_CLASSES).to(device)
    ce_weights = torch.tensor(CE_CLASS_WEIGHTS, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=ce_weights)
    logger.info("CE class weights=%s", list(CE_CLASS_WEIGHTS))
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
    }
    best_f1 = -1.0
    epochs_no_improve = 0
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.models_dir / "model_best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_loss = float(val_metrics["loss"])
        val_f1 = float(val_metrics["macro_f1"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f val_macro_f1=%.4f lr=%.2e",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_f1,
            current_lr,
        )

        if val_f1 > best_f1 + 1e-6:
            best_f1 = val_f1
            epochs_no_improve = 0
            save_checkpoint(
                best_path,
                model,
                epoch=epoch,
                val_macro_f1=val_f1,
                meta={
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "sampler_target_ratios": list(SAMPLER_TARGET_RATIOS),
                    "ce_class_weights": list(CE_CLASS_WEIGHTS),
                    "ce_weighted": True,
                },
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                logger.info(
                    "Early stopping at epoch %d (no Macro F1 improvement for %d epochs)",
                    epoch,
                    args.patience,
                )
                break

    plot_training_curves(history, args.figures_dir / "training_loss.png")

    if best_path.is_file():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info(
            "Loaded best checkpoint from epoch %s (val Macro F1=%.4f)",
            ckpt.get("epoch"),
            ckpt.get("val_macro_f1", float("nan")),
        )
    else:
        logger.warning("No checkpoint found; evaluating last epoch weights")

    val_metrics = evaluate(model, val_loader, criterion, device)
    print("=== Validation evaluation (argmax) ===")
    print_acceptance(val_metrics["y_true"], val_metrics["y_pred"])

    best_tau, val_cal_summary = calibrate_afib_threshold(
        val_metrics["y_true"], val_metrics["y_prob"]
    )
    val_cal_pred = predict_with_thresholds(val_metrics["y_prob"], tau=best_tau)
    print(
        f"=== Validation evaluation (calibrated, tau={best_tau:.2f}) ==="
    )
    print_acceptance(val_metrics["y_true"], val_cal_pred)
    logger.info("Validation calibrated summary: %s", val_cal_summary)

    test_metrics = evaluate(model, test_loader, criterion, device)
    print("=== Test evaluation (argmax) ===")
    print_acceptance(test_metrics["y_true"], test_metrics["y_pred"])

    test_cal_pred = predict_with_thresholds(test_metrics["y_prob"], tau=best_tau)
    print(f"=== Test evaluation (calibrated, tau={best_tau:.2f}) ===")
    print_acceptance(test_metrics["y_true"], test_cal_pred)

    plot_confusion_matrix(
        test_metrics["y_true"],
        test_cal_pred,
        args.figures_dir / "confusion_matrix.png",
    )
    auc_scores = plot_roc_curves(
        test_metrics["y_true"],
        test_metrics["y_prob"],
        args.figures_dir / "roc_curve.png",
    )
    if auc_scores:
        logger.info("ROC AUC scores: %s", auc_scores)

    if best_path.is_file():
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        ckpt["calibrated_tau"] = best_tau
        ckpt["noise_override_threshold"] = NOISE_OVERRIDE_THRESHOLD
        torch.save(ckpt, best_path)

    export_onnx(model, args.models_dir / "cardio_model.onnx", device=device)

    export_onnx(model, args.models_dir / "cardio_cnn_lstm.onnx", device=device)
    logger.info("Training pipeline complete")

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CardioClassifier on MIT-BIH AAMI window datasets."
    )
    parser.add_argument(
        "--train-npz",
        type=Path,
        default=Path("data/processed/dataset_train.npz"),
        help="Training NPZ path",
    )
    parser.add_argument(
        "--test-npz",
        type=Path,
        default=Path("data/processed/dataset_test.npz"),
        help="Held-out test NPZ path",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8, help="Early-stopping patience")
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory for checkpoints and ONNX",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("reports/figures"),
        help="Directory for evaluation plots",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available",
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
    run_training(args)

if __name__ == "__main__":
    main()
