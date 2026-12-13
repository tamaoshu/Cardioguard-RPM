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

from model import WINDOW_SAMPLES, CardioClassifier

logger = logging.getLogger(__name__)

CLASS_NAMES: Final[tuple[str, ...]] = ("Normal", "AFib/Arrhythmia", "Noise")
NUM_CLASSES: Final[int] = 3
PATHOLOGY_CLASS: Final[int] = 1
NOISE_CLASS: Final[int] = 2
MACRO_F1_TARGET: Final[float] = 0.85
PATHOLOGY_RECALL_TARGET: Final[float] = 0.88
SAMPLER_TARGET_RATIOS: Final[tuple[float, float, float]] = (0.40, 0.32, 0.28) # частка вікон у батчах для кожного класу
LABEL_SMOOTHING: Final[float] = 0.05
GRAD_CLIP_NORM: Final[float] = 1.0
AUG_PROB: Final[float] = 0.5 
DEFAULT_VAL_SIZE: Final[float] = 0.25
RECALL_FLOOR: Final[float] = 0.80
NOISE_OVERRIDE_THRESHOLD: Final[float] = 0.5
DEFAULT_TAU_AFIB: Final[float] = 0.5
CALIBRATION_MIN_GAIN: Final[float] = 0.01
TAU_SEARCH_MIN: Final[float] = 0.10
TAU_SEARCH_MAX: Final[float] = 0.90
TAU_SEARCH_STEP: Final[float] = 0.02
TAU_NOISE_SEARCH_MIN: Final[float] = 0.30
TAU_NOISE_SEARCH_MAX: Final[float] = 0.90
TAU_NOISE_SEARCH_STEP: Final[float] = 0.05
EMA_DECAY: Final[float] = 0.999
SPLIT_SEARCH_TRIALS: Final[int] = 300
SPLIT_MIN_PATIENTS_PER_CLASS: Final[int] = 2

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
        x = torch.from_numpy(window).unsqueeze(0)  
        y = torch.tensor(self.y[index], dtype=torch.int64)
        return x, y

def _augment_window(window: np.ndarray) -> np.ndarray:
    out = window.astype(np.float32, copy=True)
    shift = int(np.random.randint(-50, 51))
    out = np.roll(out, shift)
    scale = float(np.random.uniform(0.85, 1.15))
    out *= scale
    # Noise / drift are applied independently with probability AUG_PROB so the model
    # also sees clean windows (otherwise every Normal window looked slightly noisy).
    if np.random.random() < AUG_PROB:
        noise_std = float(np.random.uniform(0.01, 0.08))
        out += np.random.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    if np.random.random() < AUG_PROB:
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

def calibrate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    tau_grid: np.ndarray | None = None,
    noise_grid: np.ndarray | None = None,
    recall_floor: float = RECALL_FLOOR,
) -> tuple[float, float, dict[str, float]]:
    """Підбір порогів для класифікації за допомогою перевірки на валідаційних даних
    Args:
        y_true: (N, ) - дійсні мітки класів
        y_prob: (N, num_classes) - предсказані ймовірності
        tau_grid: (M, ) - сітка значень tau_afib
        noise_grid: (K, ) - сітка значень tau_noise
        recall_floor: (float) - мінімальний рівень відгуку
    Returns:
        tau_afib: (float) - вибрані значення tau_afib
        tau_noise: (float) - вибрані значення tau_noise
        info: (dict) - інформація про вибрані пороги
    """
    if tau_grid is None:
        tau_grid = np.round(
            np.arange(TAU_SEARCH_MIN, TAU_SEARCH_MAX + 1e-9, TAU_SEARCH_STEP), 4
        )
    if noise_grid is None:
        noise_grid = np.round(
            np.arange(
                TAU_NOISE_SEARCH_MIN,
                TAU_NOISE_SEARCH_MAX + 1e-9,
                TAU_NOISE_SEARCH_STEP,
            ),
            4,
        )

    def _score(tau_afib: float, tau_noise: float) -> tuple[tuple[float, ...], dict[str, float]]:
        preds = predict_with_thresholds(
            y_prob, tau=float(tau_afib), noise_threshold=float(tau_noise)
        )
        _, rec, _, _ = precision_recall_fscore_support(
            y_true, preds, labels=list(range(NUM_CLASSES)), zero_division=0
        )
        macro = float(f1_score(y_true, preds, average="macro", zero_division=0))
        min_rec = float(np.min(rec))
        feasible = min_rec >= recall_floor
        info = {
            "tau": float(tau_afib),
            "noise_threshold": float(tau_noise),
            "macro_f1": macro,
            "min_class_recall": min_rec,
            "pathology_recall": float(rec[PATHOLOGY_CLASS]),
            "floor_met": float(feasible),
        }
        return (1.0 if feasible else 0.0, macro), info

    default_key, default_info = _score(DEFAULT_TAU_AFIB, NOISE_OVERRIDE_THRESHOLD)

    best_key = default_key
    best = default_info
    for tau_noise in noise_grid:
        for tau_afib in tau_grid:
            key, info = _score(float(tau_afib), float(tau_noise))
            if key > best_key:
                best_key, best = key, info

    accepted = best is not default_info and (
        best_key[0] > default_key[0]
        or best_key[1] >= default_key[1] + CALIBRATION_MIN_GAIN
    )
    chosen = best if accepted else default_info

    logger.info(
        "Thresholds %s: tau_afib=%.2f tau_noise=%.2f | val macro_f1=%.4f "
        "(default pair: %.4f) | min_class_recall=%.4f | path_rec=%.4f | "
        "recall_floor(%.2f) %s",
        "calibrated" if accepted else "kept at defaults (no reliable gain)",
        chosen["tau"],
        chosen["noise_threshold"],
        chosen["macro_f1"],
        default_info["macro_f1"],
        chosen["min_class_recall"],
        chosen["pathology_recall"],
        recall_floor,
        "met" if chosen["floor_met"] else "NOT met",
    )
    return chosen["tau"], chosen["noise_threshold"], chosen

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
    """ Груповий розподіл даних на тренувальні і валідаційні
    Args:
        X: (N, L) - вхідні дані
        y: (N, ) - дійсні мітки класів
        record_ids: (N, ) - ID пацієнтів
        test_size: (float) - частка валідаційних даних
        random_state: (int) - seed для генератора випадкових чисел
    Returns:
        X_train: (N_train, L) - тренувальні дані
        y_train: (N_train, ) - тренувальні мітки класів

    """
    patient_groups = patient_groups_from_record_ids(record_ids)
    overall = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    overall /= overall.sum()

    best: tuple[float, np.ndarray, np.ndarray] | None = None
    best_valid = False
    for trial in range(SPLIT_SEARCH_TRIALS):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=test_size, random_state=random_state + trial
        )
        train_idx, val_idx = next(splitter.split(X, y, groups=patient_groups))
        val_counts = np.bincount(y[val_idx], minlength=NUM_CLASSES).astype(np.float64)
        val_dist = val_counts / max(val_counts.sum(), 1.0)
        dist = float(np.abs(val_dist - overall).sum())
        patients_ok = all(
            np.unique(patient_groups[val_idx][y[val_idx] == c]).size
            >= SPLIT_MIN_PATIENTS_PER_CLASS
            for c in range(NUM_CLASSES)
        )
        if (patients_ok and not best_valid) or (
            patients_ok == best_valid and (best is None or dist < best[0])
        ):
            best = (dist, train_idx, val_idx)
            best_valid = patients_ok

    assert best is not None
    _, train_idx, val_idx = best
    logger.info(
        "Group split: train windows=%d (patients=%d) | val windows=%d (patients=%d) | "
        "val class dist=%s vs overall=%s | min-patients-per-class rule %s",
        train_idx.size,
        np.unique(patient_groups[train_idx]).size,
        val_idx.size,
        np.unique(patient_groups[val_idx]).size,
        np.round(np.bincount(y[val_idx], minlength=NUM_CLASSES) / val_idx.size, 3),
        np.round(overall, 3),
        "met" if best_valid else "NOT met",
    )
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


def patient_groups_from_record_ids(record_ids: np.ndarray) -> np.ndarray:
    """Map persisted record IDs to leakage-safe patient group IDs."""
    groups = np.asarray(record_ids, dtype=np.int64).copy()
    nstdb_mask = groups >= 20_000_000
    groups[nstdb_mask] = (groups[nstdb_mask] - 20_000_000) // 100
    groups[np.isin(groups, [201, 202])] = 201
    return groups


class WeightEMA:
    """Експоненціальне рухоме середнє ваг моделі"""

    def __init__(self, model: nn.Module, decay: float = EMA_DECAY) -> None:
        import copy

        self.decay = decay
        self.updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        ema_state = self.module.state_dict()
        for name, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                ema_state[name].mul_(d).add_(value.detach(), alpha=1.0 - d)
            else:
                ema_state[name].copy_(value)


def selection_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Балансований бал для вибору контрольної точки: 0.5*середній відгук + 0.5*мінімальний відгук"""
    _, rec, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0
    )
    return float(0.5 * np.mean(rec) + 0.5 * np.min(rec))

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
    ema: WeightEMA | None = None,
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
        optimizer.step()
        if ema is not None:
            ema.update(model)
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

class _OnnxAttentionExportWrapper(nn.Module):
    """Обгортка для експортування моделі з вагами уваги"""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(x, return_attention=True)  # type: ignore[misc]


ONNX_PARITY_TOL: Final[float] = 1e-4


def export_onnx(
    model: nn.Module,
    onnx_path: Path,
    device: torch.device,
    *,
    metadata: dict[str, str] | None = None,
) -> float:
    """Експорт у ONNX (opset 17) з перевіркою parity.

    Модель з увагою дає виходи ``logits`` і ``attention``; модель без уваги —
    лише ``logits`` (рівномірні ваги не експортуються як «увага»).
    ``metadata`` записується в ``metadata_props`` графа.
    Повертає максимальну абсолютну розбіжність виходів PyTorch і ONNX.
    """
    import onnx
    import onnxruntime as ort

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    with_attention = bool(getattr(model, "use_attention", True))
    dummy = torch.randn(1, 1, WINDOW_SAMPLES, device=device)
    export_model: nn.Module = (
        _OnnxAttentionExportWrapper(model).to(device).eval() if with_attention else model
    )
    output_names = ["logits", "attention"] if with_attention else ["logits"]
    dynamic_axes = {name: {0: "batch_size"} for name in ["input", *output_names]}

    torch.onnx.export(
        export_model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    meta = {"use_attention": str(with_attention).lower(), **(metadata or {})}
    del onnx_model.metadata_props[:]
    for key, value in meta.items():
        entry = onnx_model.metadata_props.add()
        entry.key = str(key)
        entry.value = str(value)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(onnx_path))
    logger.info("Exported ONNX to %s (outputs=%s)", onnx_path, output_names)

    with torch.no_grad():
        torch_out = export_model(dummy)
    torch_outs = list(torch_out) if isinstance(torch_out, tuple) else [torch_out]
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = session.run(None, {"input": dummy.detach().cpu().numpy()})
    if len(ort_outs) != len(output_names):
        raise RuntimeError(f"Expected {len(output_names)} ONNX outputs, got {len(ort_outs)}")
    max_diff = max(
        float(np.max(np.abs(t.detach().cpu().numpy() - o)))
        for t, o in zip(torch_outs, ort_outs)
    )
    if max_diff >= ONNX_PARITY_TOL:
        raise RuntimeError(f"ONNX parity check failed: max abs diff={max_diff:.6g}")
    logger.info("ONNX verification OK | max abs diff=%.6g", max_diff)
    return max_diff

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
                "CUDA is not available. "
            )

    X_all, y_all, record_ids = load_npz_dataset(args.train_npz)
    X_train, y_train, X_val, y_val = group_train_val_split(
        X_all, y_all, record_ids, test_size=args.val_size, random_state=args.seed
    )
    X_test, y_test, _ = load_npz_dataset(args.test_npz)

    use_attention = not bool(args.no_attention)
    use_ema = not bool(args.no_ema)
    aug_prob = 0.0 if args.no_augment else AUG_PROB
    train_dataset = ECGDataset(X_train, y_train, augment=aug_prob > 0.0)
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

    model = CardioClassifier(
        num_classes=NUM_CLASSES, use_attention=use_attention
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    arch_name = (
        "CNN-BiLSTM-TemporalAttention+avg+max"
        if use_attention
        else "CNN-BiLSTM-avg+max"
    )
    logger.info(
        "Loss: CrossEntropy (label_smoothing=%.2f, unweighted) | grad_clip=%.1f | "
        "aug_prob=%.2f | use_attention=%s | use_ema=%s | arch=%s",
        LABEL_SMOOTHING,
        GRAD_CLIP_NORM,
        aug_prob,
        use_attention,
        use_ema,
        arch_name,
    )
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
    }
    ema = WeightEMA(model, decay=EMA_DECAY) if use_ema else None
    best_score = -1.0
    epochs_no_improve = 0
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.models_dir / "model_best.pt"

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, ema=ema
        )
        eval_model = ema.module if ema is not None else model
        val_metrics = evaluate(eval_model, val_loader, criterion, device)
        val_loss = float(val_metrics["loss"])
        val_f1 = float(val_metrics["macro_f1"])
        score = selection_score(val_metrics["y_true"], val_metrics["y_pred"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)

        scheduler.step()
        current_lr = float(optimizer.param_groups[0]["lr"])
        logger.info(
            "Epoch %02d/%02d | train_loss=%.4f val_loss=%.4f val_macro_f1=%.4f "
            "val_select=%.4f lr=%.2e",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_f1,
            score,
            current_lr,
        )

        if score > best_score + 1e-6:
            best_score = score
            epochs_no_improve = 0
            save_checkpoint(
                best_path,
                eval_model,
                epoch=epoch,
                val_macro_f1=val_f1,
                meta={
                    "seed": args.seed,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "sampler_target_ratios": list(SAMPLER_TARGET_RATIOS),
                    "label_smoothing": LABEL_SMOOTHING,
                    "grad_clip_norm": GRAD_CLIP_NORM,
                    "aug_prob": aug_prob,
                    "use_attention": use_attention,
                    "use_ema": use_ema,
                    "val_size": args.val_size,
                    "ema_decay": EMA_DECAY if use_ema else None,
                    "val_selection_score": score,
                    "architecture": arch_name,
                },
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                logger.info(
                    "Early stopping at epoch %d (no selection-score improvement for %d epochs)",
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

    if args.calibrate_thresholds:
        best_tau, best_noise_thr, val_cal_summary = calibrate_thresholds(
            val_metrics["y_true"], val_metrics["y_prob"]
        )
    else:
        best_tau, best_noise_thr = DEFAULT_TAU_AFIB, NOISE_OVERRIDE_THRESHOLD
        val_cal_summary = {"tau": best_tau, "noise_threshold": best_noise_thr}
        logger.info(
            "Thresholds fixed at defaults: tau_afib=%.2f tau_noise=%.2f "
            "(use --calibrate-thresholds to tune on validation)",
            best_tau,
            best_noise_thr,
        )
    val_cal_pred = predict_with_thresholds(
        val_metrics["y_prob"], tau=best_tau, noise_threshold=best_noise_thr
    )
    print(
        f"=== Validation evaluation (calibrated, tau_afib={best_tau:.2f}, "
        f"tau_noise={best_noise_thr:.2f}) ==="
    )
    print_acceptance(val_metrics["y_true"], val_cal_pred)
    logger.info("Validation calibrated summary: %s", val_cal_summary)

    test_metrics = evaluate(model, test_loader, criterion, device)
    print("=== Test evaluation (argmax) ===")
    print_acceptance(test_metrics["y_true"], test_metrics["y_pred"])

    test_cal_pred = predict_with_thresholds(
        test_metrics["y_prob"], tau=best_tau, noise_threshold=best_noise_thr
    )
    print(
        f"=== Test evaluation (calibrated, tau_afib={best_tau:.2f}, "
        f"tau_noise={best_noise_thr:.2f}) ==="
    )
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
        ckpt["noise_override_threshold"] = best_noise_thr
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
        default=Path("data/processed/dataset_train_split_v2.npz"),
        help="Training NPZ path",
    )
    parser.add_argument(
        "--test-npz",
        type=Path,
        default=Path("data/processed/dataset_test_split_v2.npz"),
        help="Held-out test NPZ path",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15, help="Early-stopping patience")
    parser.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--calibrate-thresholds",
        action="store_true",
        help="Tune tau_afib / tau_noise on the validation split (off by default)",
    )
    parser.add_argument(
        "--no-attention",
        action="store_true",
        help="Ablation: CNN-BiLSTM with avg/max pooling only (no Temporal Attention)",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="Ablation: disable EMA weight averaging for val/checkpointing",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Ablation: disable train-time window augmentation",
    )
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
