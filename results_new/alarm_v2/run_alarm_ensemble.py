"""Session 8 B2: alarm grids on calibrated ensemble probabilities.

Requires:
  - selection_rule_A.md
  - ensemble_calibrated_{oof,test}.parquet (from run_ensemble.py)
  - windows_* parquet for kSQI / metadata join

Phases mirror run_alarm_v2: oof → chosen JSON → test.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = Path(__file__).resolve().parent
for p in (ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_alarms import load_ksqi_threshold, prepare_frame  # noqa: E402
from run_alarm_v2 import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    SENS_FLOOR,
    config_from_chosen,
    eval_chosen_on_frame,
    plot_pareto,
    run_bootstrap,
    run_oof_grid,
    select_family,
)

logger = logging.getLogger(__name__)

OUT_DIR = Path("results_new/alarm_v2")
WINDOWS_OOF = Path("results_new/sqi/windows_oof.parquet")
WINDOWS_TEST = Path("results_new/sqi/windows_test.parquet")
ALIGNMENT = Path("results_new/sqi/alignment.json")
SELECTION_RULE = OUT_DIR / "selection_rule_A.md"


def merge_ensemble_with_sqi(ens_path: Path, windows_path: Path) -> pd.DataFrame:
    ens = pd.read_parquet(ens_path)
    windows = pd.read_parquet(windows_path)
    key = ["record_id", "window_start"]
    ens_keys = ens[key].reset_index(drop=True)
    win_keys = windows[key].reset_index(drop=True)
    if not ens_keys.equals(win_keys):
        # Align by merge (safe if same multiset but different order).
        merged = windows.drop(columns=["p_normal", "p_arr", "p_noise"], errors="ignore").merge(
            ens[key + ["p_normal", "p_arr", "p_noise", "y_true", "patient_group", "fs"]],
            on=key,
            how="inner",
            suffixes=("_win", ""),
        )
        if "y_true_win" in merged.columns:
            if not (merged["y_true"] == merged["y_true_win"]).all():
                raise ValueError("y_true mismatch after ensemble/windows merge")
            merged = merged.drop(columns=["y_true_win"])
        if len(merged) != len(ens):
            raise ValueError(
                f"merge size {len(merged)} != ensemble {len(ens)} — check keys"
            )
        frame_src = merged
    else:
        frame_src = windows.copy()
        frame_src["p_normal"] = ens["p_normal"].to_numpy()
        frame_src["p_arr"] = ens["p_arr"].to_numpy()
        frame_src["p_noise"] = ens["p_noise"].to_numpy()
        # Keep y_true/patient_group/fs from windows (verified equal in ensemble build).
    thr = load_ksqi_threshold(ALIGNMENT)
    return prepare_frame(frame_src, ksqi_threshold=thr)


def phase_oof(out_dir: Path) -> None:
    if not SELECTION_RULE.exists():
        raise FileNotFoundError(SELECTION_RULE)
    ens_oof = out_dir / "ensemble_calibrated_oof.parquet"
    if not ens_oof.exists():
        raise FileNotFoundError(f"Missing {ens_oof}; run run_ensemble.py first")

    frame = merge_ensemble_with_sqi(ens_oof, WINDOWS_OOF)
    logger.info("Running ensemble-calibrated OOF alarm grid")
    grid = run_oof_grid(frame)
    grid_path = out_dir / "alarm_ensemble_grid_oof.csv"
    grid.to_csv(grid_path, index=False)
    logger.info("Wrote %s (%d rows)", grid_path, len(grid))

    chosen = {
        "selection_rule": str(SELECTION_RULE).replace("\\", "/"),
        "sens_floor": SENS_FLOOR,
        "probabilities": "ensemble_calibrated",
        "selected_before_test_evaluation": True,
        "legacy": select_family(grid, "legacy"),
        "hysteresis": select_family(grid, "hysteresis"),
    }
    chosen_path = out_dir / "alarm_ensemble_chosen_configs.json"
    chosen_path.write_text(
        json.dumps(chosen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Wrote %s", chosen_path)


def phase_test(out_dir: Path) -> None:
    chosen_path = out_dir / "alarm_ensemble_chosen_configs.json"
    if not chosen_path.exists():
        raise FileNotFoundError(chosen_path)
    chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    ens_test = out_dir / "ensemble_calibrated_test.parquet"
    frame = merge_ensemble_with_sqi(ens_test, WINDOWS_TEST)

    legacy_cfg = config_from_chosen(chosen["legacy"])
    hyst_cfg = config_from_chosen(chosen["hysteresis"])
    test_rows = pd.DataFrame(
        [
            eval_chosen_on_frame(frame, split="test", cfg=legacy_cfg),
            eval_chosen_on_frame(frame, split="test", cfg=hyst_cfg),
        ]
    )
    test_rows["oof_selected"] = [
        bool(chosen["legacy"].get("selected")),
        bool(chosen["hysteresis"].get("selected")),
    ]
    test_path = out_dir / "alarm_ensemble_test_eval.csv"
    test_rows.to_csv(test_path, index=False)
    logger.info("Wrote %s", test_path)

    boot = run_bootstrap(frame, legacy_cfg=legacy_cfg, new_cfg=hyst_cfg)
    boot_path = out_dir / "alarm_ensemble_bootstrap.csv"
    boot.to_csv(boot_path, index=False)
    logger.info("Wrote %s", boot_path)

    oof_grid = pd.read_csv(out_dir / "alarm_ensemble_grid_oof.csv")
    plot_pareto(
        oof_grid, chosen, test_rows, out_dir / "alarm_ensemble_pareto.png"
    )
    logger.info("Wrote alarm_ensemble_pareto.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("oof", "test", "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in {"oof", "all"}:
        phase_oof(args.out_dir)
    if args.phase in {"test", "all"}:
        phase_test(args.out_dir)


if __name__ == "__main__":
    main()
