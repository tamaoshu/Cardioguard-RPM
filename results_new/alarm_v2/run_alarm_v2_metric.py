"""Session 8b: OOF/test alarm grids under v2 time-window detection metric.

Does not overwrite v1 artifacts. Test phase requires chosen_configs_v2.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = Path(__file__).resolve().parent
for p in (ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from alarm_engine import HysteresisConfig, replay_record_hysteresis, theta_out_grid  # noqa: E402
from eval_alarms import (  # noqa: E402
    K_GRID,
    SQI_MODES,
    THETA_GRID,
    replay_record,
)
from metric_v2 import summarize_replay_v2  # noqa: E402
from run_alarm_v2 import (  # noqa: E402
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    OUT_DIR,
    R_GRID,
    SEED42_OOF,
    SEED42_TEST,
    SENS_FLOOR,
    SMOOTH_GRID,
    WINDOWS_OOF,
    WINDOWS_TEST,
    config_from_chosen,
    load_prepared,
    select_family,
)

logger = logging.getLogger(__name__)
SELECTION_RULE_V2 = OUT_DIR / "selection_rule_A_v2.md"


def _sorted_stream(group: pd.DataFrame, *, sqi_barrier: bool):
    g = group.sort_values("window_start", kind="mergesort")
    starts = g["window_start"].tolist()
    fs = g["fs"].tolist()
    sqi_vals = (
        g["sqi_mapped"].to_numpy(dtype=np.float64).tolist()
        if sqi_barrier
        else [1.0] * len(g)
    )
    return g, starts, fs, sqi_vals


def evaluate_legacy_v2(
    frame: pd.DataFrame,
    *,
    split: str,
    theta: float,
    k: int,
    sqi_mode: str,
) -> dict[str, Any]:
    sqi_barrier = sqi_mode == "pre_filter_ksqi"
    bundles = []
    streams = []
    for rid, group in frame.groupby("record_id", sort=False):
        g, starts, fs, sqi_vals = _sorted_stream(group, sqi_barrier=sqi_barrier)
        bundle = replay_record(
            int(rid),
            starts,
            fs,
            g["y_true"].tolist(),
            g["p_arr"].tolist(),
            g["predicted_noise"].tolist(),
            sqi_vals,
            k=int(k),
            theta=float(theta),
            sqi_barrier=sqi_barrier,
        )
        bundles.append(bundle)
        streams.append((starts, fs))
    stats = summarize_replay_v2(bundles, streams, k=int(k))
    return {
        "family": "legacy",
        "split": split,
        "source": "all",
        "theta": float(theta),
        "theta_in": float(theta),
        "theta_out": float("nan"),
        "k": int(k),
        "refractory": 0,
        "smooth": "none",
        "sqi_mode": sqi_mode,
        **stats,
    }


def evaluate_hysteresis_v2(
    frame: pd.DataFrame,
    *,
    split: str,
    config: HysteresisConfig,
) -> dict[str, Any]:
    sqi_barrier = config.sqi_mode == "pre_filter_ksqi"
    bundles = []
    streams = []
    for rid, group in frame.groupby("record_id", sort=False):
        g, starts, fs, sqi_vals = _sorted_stream(group, sqi_barrier=sqi_barrier)
        bundle = replay_record_hysteresis(
            int(rid),
            starts,
            fs,
            g["y_true"].tolist(),
            g["p_arr"].tolist(),
            g["predicted_noise"].tolist(),
            sqi_vals,
            config=config,
        )
        bundles.append(bundle)
        streams.append((starts, fs))
    stats = summarize_replay_v2(bundles, streams, k=int(config.k))
    return {
        "family": "hysteresis",
        "split": split,
        "source": "all",
        "theta": float(config.theta_in),
        "theta_in": float(config.theta_in),
        "theta_out": float(config.theta_out),
        "k": int(config.k),
        "refractory": int(config.refractory),
        "smooth": config.smooth,
        "sqi_mode": config.sqi_mode,
        **stats,
    }


def run_oof_grid_v2(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for theta in THETA_GRID:
        for k in K_GRID:
            for sqi_mode in SQI_MODES:
                rows.append(
                    evaluate_legacy_v2(
                        frame, split="oof", theta=float(theta), k=int(k), sqi_mode=sqi_mode
                    )
                )
    logger.info("legacy OOF v2 grid done: %d rows", 24)

    n_hyst = 0
    for smooth in SMOOTH_GRID:
        for theta_in in THETA_GRID:
            for theta_out in theta_out_grid(float(theta_in)):
                for k in K_GRID:
                    for refractory in R_GRID:
                        for sqi_mode in SQI_MODES:
                            cfg = HysteresisConfig(
                                theta_in=float(theta_in),
                                theta_out=float(theta_out),
                                k=int(k),
                                refractory=int(refractory),
                                smooth=smooth,  # type: ignore[arg-type]
                                sqi_mode=sqi_mode,
                            )
                            rows.append(
                                evaluate_hysteresis_v2(frame, split="oof", config=cfg)
                            )
                            n_hyst += 1
                            if n_hyst % 100 == 0:
                                logger.info("hysteresis v2 progress: %d", n_hyst)
    logger.info("hysteresis OOF v2 grid done: %d rows", n_hyst)
    return pd.DataFrame(rows)


def eval_chosen_v2(
    frame: pd.DataFrame, *, split: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    if cfg["family"] == "legacy":
        return evaluate_legacy_v2(
            frame,
            split=split,
            theta=float(cfg["theta_in"]),
            k=int(cfg["k"]),
            sqi_mode=str(cfg["sqi_mode"]),
        )
    hyst = HysteresisConfig(
        theta_in=float(cfg["theta_in"]),
        theta_out=float(cfg["theta_out"]),
        k=int(cfg["k"]),
        refractory=int(cfg["refractory"]),
        smooth=str(cfg["smooth"]),  # type: ignore[arg-type]
        sqi_mode=str(cfg["sqi_mode"]),
    )
    return evaluate_hysteresis_v2(frame, split=split, config=hyst)


def _metrics_subset(
    frame: pd.DataFrame, groups: Sequence[str], cfg: dict[str, Any]
) -> tuple[float, float, float]:
    subset = frame.loc[frame["patient_group"].astype(str).isin(set(groups))]
    if subset.empty:
        return float("nan"), float("nan"), float("nan")
    row = eval_chosen_v2(subset, split="boot", cfg=cfg)
    return (
        float(row["episode_sensitivity"]),
        float(row["false_alerts_per_hour"]),
        float(row["alerts_per_episode"]),
    )


def run_bootstrap_v2(
    frame: pd.DataFrame,
    *,
    legacy_cfg: dict[str, Any],
    new_cfg: dict[str, Any],
) -> pd.DataFrame:
    groups = sorted(frame["patient_group"].astype(str).unique())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    fa_ratios: list[float] = []
    sens_diffs: list[float] = []
    ape_ratios: list[float] = []
    n_skip_fa = n_skip_sens = n_skip_ape = 0
    for _ in range(BOOTSTRAP_SAMPLES):
        draw = rng.choice(groups, size=len(groups), replace=True).tolist()
        sens_l, fa_l, ape_l = _metrics_subset(frame, draw, legacy_cfg)
        sens_n, fa_n, ape_n = _metrics_subset(frame, draw, new_cfg)
        if not (np.isfinite(fa_l) and np.isfinite(fa_n) and fa_l > 0):
            n_skip_fa += 1
        else:
            fa_ratios.append(float(fa_n / fa_l))
        if not (np.isfinite(sens_l) and np.isfinite(sens_n)):
            n_skip_sens += 1
        else:
            sens_diffs.append(float(sens_n - sens_l))
        if not (np.isfinite(ape_l) and np.isfinite(ape_n) and ape_l > 0):
            n_skip_ape += 1
        else:
            ape_ratios.append(float(ape_n / ape_l))

    def _ci(vals: list[float]) -> tuple[float, float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == 0:
            return float("nan"), float("nan"), float("nan")
        return (
            float(np.mean(arr)),
            float(np.percentile(arr, 2.5)),
            float(np.percentile(arr, 97.5)),
        )

    rows = []
    for metric, vals, skipped in (
        ("fa_per_hour_ratio_new_over_legacy", fa_ratios, n_skip_fa),
        ("episode_sensitivity_diff_new_minus_legacy", sens_diffs, n_skip_sens),
        ("alerts_per_episode_ratio_new_over_legacy", ape_ratios, n_skip_ape),
    ):
        mean, lo, hi = _ci(vals)
        rows.append(
            {
                "metric": metric,
                "mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "n_valid": len(vals),
                "n_skipped": skipped,
                "bootstrap_samples": BOOTSTRAP_SAMPLES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "n_patient_groups": len(groups),
            }
        )
    return pd.DataFrame(rows)


def _enrich_chosen_row(block_cfg: dict[str, Any], row: pd.Series) -> None:
    """Attach n_alerts / alerts_per_episode into chosen config dict from grid row."""
    block_cfg["oof_n_alerts"] = int(row["n_alerts"])
    block_cfg["oof_alerts_per_episode"] = float(row["alerts_per_episode"])


def select_family_v2(oof_grid: pd.DataFrame, family: str) -> dict[str, Any]:
    result = select_family(oof_grid, family)
    key = "config" if result.get("selected") else "diagnostic"
    cfg = result[key]
    # Re-find matching row for n_alerts fields already in _row_to_config? extend.
    mask = oof_grid["family"] == family
    sub = oof_grid.loc[mask]
    # Match on parameters
    q = sub
    q = q.loc[q["k"] == cfg["k"]]
    q = q.loc[q["refractory"] == cfg["refractory"]]
    q = q.loc[q["smooth"] == cfg["smooth"]]
    q = q.loc[q["sqi_mode"] == cfg["sqi_mode"]]
    q = q.loc[np.isclose(q["theta_in"].astype(float), float(cfg["theta_in"]))]
    if cfg["theta_out"] is None:
        q = q.loc[q["theta_out"].isna()]
    else:
        q = q.loc[np.isclose(q["theta_out"].astype(float), float(cfg["theta_out"]))]
    if len(q) != 1:
        raise RuntimeError(f"Could not uniquely re-find chosen row for {family}: {len(q)}")
    _enrich_chosen_row(cfg, q.iloc[0])
    # Also put into top-level config fields via _row_to_config extension already done
    return result


def phase_oof(out_dir: Path) -> None:
    if not SELECTION_RULE_V2.exists():
        raise FileNotFoundError(SELECTION_RULE_V2)
    logger.info("Loading OOF only for v2 grid")
    oof = load_prepared(WINDOWS_OOF, SEED42_OOF, label="oof")
    grid = run_oof_grid_v2(oof)
    grid_path = out_dir / "grid_oof_v2.csv"
    grid.to_csv(grid_path, index=False)
    logger.info("Wrote %s (%d rows)", grid_path, len(grid))

    chosen = {
        "selection_rule": str(SELECTION_RULE_V2).replace("\\", "/"),
        "metric_version": 2,
        "post_hoc_after_diagnostics": True,
        "sens_floor": SENS_FLOOR,
        "lead_sec": 10.0,
        "selected_before_test_evaluation": True,
        "legacy": select_family_v2(grid, "legacy"),
        "hysteresis": select_family_v2(grid, "hysteresis"),
    }
    chosen_path = out_dir / "chosen_configs_v2.json"
    chosen_path.write_text(
        json.dumps(chosen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Wrote %s", chosen_path)


def phase_test(out_dir: Path) -> None:
    chosen_path = out_dir / "chosen_configs_v2.json"
    if not chosen_path.exists():
        raise FileNotFoundError("chosen_configs_v2.json missing — run --phase oof first")
    chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    if not chosen.get("selected_before_test_evaluation"):
        raise RuntimeError("chosen_configs_v2.json not frozen before test")

    logger.info("Loading test for v2 evaluation")
    test = load_prepared(WINDOWS_TEST, SEED42_TEST, label="test")
    legacy_cfg = config_from_chosen(chosen["legacy"])
    hyst_cfg = config_from_chosen(chosen["hysteresis"])
    test_rows = pd.DataFrame(
        [
            eval_chosen_v2(test, split="test", cfg=legacy_cfg),
            eval_chosen_v2(test, split="test", cfg=hyst_cfg),
        ]
    )
    test_rows["oof_selected"] = [
        bool(chosen["legacy"].get("selected")),
        bool(chosen["hysteresis"].get("selected")),
    ]
    test_path = out_dir / "test_eval_v2.csv"
    test_rows.to_csv(test_path, index=False)
    logger.info("Wrote %s", test_path)

    boot = run_bootstrap_v2(test, legacy_cfg=legacy_cfg, new_cfg=hyst_cfg)
    boot_path = out_dir / "bootstrap_v2.csv"
    boot.to_csv(boot_path, index=False)
    logger.info("Wrote %s", boot_path)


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
