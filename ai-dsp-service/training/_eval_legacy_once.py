
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.evaluate import compute_metrics, load_checkpoint
from training.train import (
    ECGDataset,
    evaluate,
    load_npz_dataset,
    predict_with_thresholds,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[2]
SERVICE = Path(__file__).resolve().parents[1]

def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tau, noise_thr = load_checkpoint(SERVICE / "models" / "model_best.pt", device)
    X, y, _ = load_npz_dataset(ROOT / "data" / "processed" / "dataset_test.npz")
    loader = DataLoader(ECGDataset(X, y, augment=False), batch_size=64, shuffle=False)
    out = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    pred = predict_with_thresholds(out["y_prob"], tau=tau, noise_threshold=noise_thr)
    m = compute_metrics(out["y_true"], pred)
    payload = {
        "macro_f1": float(m["macro_f1"]),
        "accuracy": float(m["accuracy"]),
        "arrhythmia_f1": float(m["arrhythmia_f1"]),
        "arrhythmia_recall": float(m["arrhythmia_recall"]),
        "arrhythmia_precision": float(m["arrhythmia_precision"]),
        "noise_f1": float(m["f1_per_class"][2]),
        "f1_per_class": [float(x) for x in m["f1_per_class"]],
        "calibrated_tau": float(tau),
    }
    out_path = ROOT / "reports" / "legacy_test_with_v2_model.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Wrote {out_path}")

if __name__ == "__main__":
    main()
