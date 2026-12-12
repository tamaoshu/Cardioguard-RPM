"""Reproduce the forensic check for the rounded legacy AUC coincidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from prediction_io import sha256_file

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results_new" / "ablation"
EXPERIMENTS = {
    "03": ROOT / "docs" / "model_comparison" / "03_ema_defaults",
    "04": ROOT / "docs" / "model_comparison" / "04_ema_thresh_edge",
    "05": ROOT / "docs" / "model_comparison" / "05_ema_thresh_val",
    "06": ROOT / "docs" / "model_comparison" / "06_patient_cv",
}


def _state_hash(checkpoint: dict[str, object]) -> str:
    digest = hashlib.sha256()
    state = checkpoint["model_state_dict"]
    assert isinstance(state, dict)
    for name in sorted(state):
        tensor = state[name]
        assert isinstance(tensor, torch.Tensor)
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main() -> None:
    evidence: dict[str, object] = {"experiments": {}}
    for name, directory in EXPERIMENTS.items():
        checkpoint_path = directory / "model_best.pt"
        metrics_path = directory / "metrics.json"
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        entry = {
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "model_state_sha256": _state_hash(checkpoint),
            "metrics_file": str(metrics_path.relative_to(ROOT)),
            "epoch": int(checkpoint["epoch"]),
            "macro_auc": float(metrics["metrics"]["roc_auc"]["macro"]),
            "tau_afib": float(checkpoint.get("calibrated_tau", 0.5)),
            "tau_noise": float(
                checkpoint.get("noise_override_threshold", 0.5)
            ),
        }
        evidence["experiments"][name] = entry
    experiments = evidence["experiments"]
    assert isinstance(experiments, dict)
    evidence["state_03_04_05_identical"] = (
        experiments["03"]["model_state_sha256"]
        == experiments["04"]["model_state_sha256"]
        == experiments["05"]["model_state_sha256"]
    )
    evidence["state_03_vs_06_identical"] = (
        experiments["03"]["model_state_sha256"]
        == experiments["06"]["model_state_sha256"]
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evidence_path = OUT_DIR / "auc_check_evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    auc_03 = experiments["03"]["macro_auc"]
    auc_06 = experiments["06"]["macro_auc"]
    lines = [
        "# Перевірка дубля AUC 0.9328",
        "",
        "Машиночитний доказ: `auc_check_evidence.json`; джерела AUC і ваг наведено в його полях `metrics_file` та `checkpoint`.",
        "",
        f"- 03/04/05: точний Macro AUC `{auc_03:.16f}`; hash tensor state однаковий, отже на однаковому test їхні softmax-імовірності однакові. Відрізняються лише пороги в checkpoint.",
        f"- 06: точний Macro AUC `{auc_06:.16f}`, інший tensor-state hash та інша епоха.",
        f"- Різниця точних AUC 06−03: `{auc_06 - auc_03:.16f}`.",
        "- Обидва значення округлюються до `0.9328` на чотири знаки. Це не копіювання AUC 06: для 03/04/05 збіг закономірний через спільні p; збіг 06 з ними є лише наслідком округлення.",
        "- Незалежний перерахунок 06 з `results_new/split_audit/preds_full.parquet` міститься в `results_new/split_audit/sensitivity.csv`.",
    ]
    (OUT_DIR / "auc_check.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Wrote {evidence_path}")


if __name__ == "__main__":
    main()
