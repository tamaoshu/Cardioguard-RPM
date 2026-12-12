"""Session 8 experiment A: legacy vs hysteresis alarm grid (offline).

Phases:
  oof   — evaluate OOF grid, write grid_oof.csv + chosen_configs.json (no test)
  test  — evaluate only the two chosen configs on test + bootstrap + pareto
  all   — oof then test (test only after chosen_configs.json exists)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from alarm_engine import (  # noqa: E402
    HysteresisConfig,
    replay_record_hysteresis,
    summarize_hysteresis,
    theta_out_grid,
)
from eval_alarms import (  # noqa: E402
    K_GRID,
    SQI_MODES,
    THETA_GRID,
    load_ksqi_threshold,
    prepare_frame,
    replay_record,
    summarize_replay,
    verify_alignment,
)

logger = logging.getLogger(__name__)

OUT_DIR = Path("results_new/alarm_v2")
WINDOWS_OOF = Path("results_new/sqi/windows_oof.parquet")
WINDOWS_TEST = Path("results_new/sqi/windows_test.parquet")
SEED42_OOF = Path(
    "results_new/ablation/runs/no_attention/seed_42/oof_predictions.parquet"
)
SEED42_TEST = Path(
    "results_new/ablation/runs/no_attention/seed_42/test_predictions.parquet"
)
ALIGNMENT = Path("results_new/sqi/alignment.json")
SELECTION_RULE = OUT_DIR / "selection_rule_A.md"

SMOOTH_GRID = ("none", "median3", "median5")
SMOOTH_RANK = {"none": 0, "median3": 1, "median5": 2}
R_GRID = (0, 5, 15, 30)
SENS_FLOOR = 0.70
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261212


def _extend_legacy_stats(stats: dict[str, float | int]) -> dict[str, float | int]:
    out = dict(stats)
    out["n_false_alarm_events"] = int(stats["n_false_alerts"])
    return out


def evaluate_legacy_on_frame(
    frame: pd.DataFrame,
    *,
    split: str,
    theta: float,
    k: int,
    sqi_mode: str,
) -> dict[str, Any]:
    sqi_barrier = sqi_mode == "pre_filter_ksqi"
    bundles = []
    for rid, group in frame.groupby("record_id", sort=False):
        g = group.sort_values("window_start", kind="mergesort")
        sqi_vals = (
            g["sqi_mapped"].to_numpy(dtype=np.float64)
            if sqi_barrier
            else np.ones(len(g), dtype=np.float64)
        )
        bundles.append(
            replay_record(
                int(rid),
                g["window_start"].tolist(),
                g["fs"].tolist(),
                g["y_true"].tolist(),
                g["p_arr"].tolist(),
                g["predicted_noise"].tolist(),
                sqi_vals.tolist(),
                k=int(k),
                theta=float(theta),
                sqi_barrier=sqi_barrier,
            )
        )
    stats = _extend_legacy_stats(summarize_replay(bundles, k=int(k)))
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


def evaluate_hysteresis_on_frame(
    frame: pd.DataFrame,
    *,
    split: str,
    config: HysteresisConfig,
) -> dict[str, Any]:
    sqi_barrier = config.sqi_mode == "pre_filter_ksqi"
    bundles = []
    for rid, group in frame.groupby("record_id", sort=False):
        g = group.sort_values("window_start", kind="mergesort")
        sqi_vals = (
            g["sqi_mapped"].to_numpy(dtype=np.float64)
            if sqi_barrier
            else np.ones(len(g), dtype=np.float64)
        )
        bundles.append(
            replay_record_hysteresis(
                int(rid),
                g["window_start"].tolist(),
                g["fs"].tolist(),
                g["y_true"].tolist(),
                g["p_arr"].tolist(),
                g["predicted_noise"].tolist(),
                sqi_vals.tolist(),
                config=config,
            )
        )
    stats = summarize_hysteresis(bundles, k=int(config.k))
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


def run_oof_grid(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # legacy: 4 * 3 * 2 = 24
    for theta in THETA_GRID:
        for k in K_GRID:
            for sqi_mode in SQI_MODES:
                rows.append(
                    evaluate_legacy_on_frame(
                        frame, split="oof", theta=float(theta), k=int(k), sqi_mode=sqi_mode
                    )
                )
    logger.info("legacy OOF grid done: %d rows", 24)

    # hysteresis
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
                                evaluate_hysteresis_on_frame(
                                    frame, split="oof", config=cfg
                                )
                            )
                            n_hyst += 1
                            if n_hyst % 100 == 0:
                                logger.info("hysteresis progress: %d", n_hyst)
    logger.info("hysteresis OOF grid done: %d rows", n_hyst)
    return pd.DataFrame(rows)


def _tie_rank_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_smooth_rank"] = out["smooth"].map(SMOOTH_RANK).fillna(0).astype(int)
    out["_sqi_rank"] = out["sqi_mode"].map({"pre_filter_ksqi": 0, "none": 1}).fillna(2)
    out["_theta_out_sort"] = out["theta_out"].fillna(-1.0)
    return out


def select_family(oof_grid: pd.DataFrame, family: str) -> dict[str, Any]:
    grid = oof_grid.loc[oof_grid["family"] == family].copy()
    if grid.empty:
        raise ValueError(f"No rows for family={family}")
    grid = _tie_rank_columns(grid)
    candidates = grid.loc[grid["episode_sensitivity"] >= SENS_FLOOR].copy()

    sort_by = [
        "false_alerts_per_hour",
        "k",
        "refractory",
        "_smooth_rank",
        "theta_in",
        "_theta_out_sort",
        "_sqi_rank",
    ]
    ascending = [True, True, True, False, False, False, True]

    if candidates.empty:
        ranked = grid.sort_values(
            by=["episode_sensitivity"] + sort_by,
            ascending=[False] + ascending,
            kind="mergesort",
        )
        best = ranked.iloc[0]
        return {
            "selected": False,
            "constraint_met": False,
            "family": family,
            "reason": f"No OOF/all point reached episode sensitivity >= {SENS_FLOOR}",
            "diagnostic": _row_to_config(best),
        }

    ranked = candidates.sort_values(by=sort_by, ascending=ascending, kind="mergesort")
    chosen = ranked.iloc[0]
    return {
        "selected": True,
        "constraint_met": True,
        "family": family,
        "config": _row_to_config(chosen),
    }


def _row_to_config(row: pd.Series) -> dict[str, Any]:
    return {
        "family": str(row["family"]),
        "theta": float(row["theta"]),
        "theta_in": float(row["theta_in"]),
        "theta_out": (
            None if pd.isna(row["theta_out"]) else float(row["theta_out"])
        ),
        "k": int(row["k"]),
        "refractory": int(row["refractory"]),
        "smooth": str(row["smooth"]),
        "sqi_mode": str(row["sqi_mode"]),
        "oof_episode_sensitivity": float(row["episode_sensitivity"]),
        "oof_false_alerts_per_hour": float(row["false_alerts_per_hour"]),
        "oof_ppv": float(row["ppv"]),
        "oof_latency_median_sec": float(row["latency_median_sec"]),
        "oof_latency_p90_sec": float(row["latency_p90_sec"]),
        "oof_n_false_alarm_events": int(row["n_false_alarm_events"]),
        "oof_n_episodes": int(row["n_episodes"]),
        "oof_n_episodes_detected": int(row["n_episodes_detected"]),
    }


def load_prepared(windows_path: Path, preds_path: Path, *, label: str) -> pd.DataFrame:
    windows = pd.read_parquet(windows_path)
    preds = pd.read_parquet(preds_path)
    verify_alignment(windows, preds, label=label)
    # Prefer windows probabilities (already FINAL_CONFIG seed 42) after verify.
    thr = load_ksqi_threshold(ALIGNMENT)
    return prepare_frame(windows, ksqi_threshold=thr)


def config_from_chosen(block: dict[str, Any]) -> dict[str, Any]:
    key = "config" if block.get("selected") else "diagnostic"
    return dict(block[key])


def eval_chosen_on_frame(
    frame: pd.DataFrame, *, split: str, cfg: dict[str, Any]
) -> dict[str, Any]:
    family = cfg["family"]
    if family == "legacy":
        return evaluate_legacy_on_frame(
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
    return evaluate_hysteresis_on_frame(frame, split=split, config=hyst)


def _metrics_on_group_subset(
    frame: pd.DataFrame, groups: Sequence[str], cfg: dict[str, Any]
) -> tuple[float, float]:
    """Return (episode_sensitivity, false_alerts_per_hour) on selected groups."""
    subset = frame.loc[frame["patient_group"].astype(str).isin(set(groups))]
    if subset.empty:
        return float("nan"), float("nan")
    row = eval_chosen_on_frame(subset, split="boot", cfg=cfg)
    return float(row["episode_sensitivity"]), float(row["false_alerts_per_hour"])


def run_bootstrap(
    frame: pd.DataFrame,
    *,
    legacy_cfg: dict[str, Any],
    new_cfg: dict[str, Any],
) -> pd.DataFrame:
    groups = sorted(frame["patient_group"].astype(str).unique())
    if len(groups) != 26:
        logger.warning("Expected 26 test patient groups, got %d", len(groups))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    ratios: list[float] = []
    sens_diffs: list[float] = []
    n_skip_fa = 0
    n_skip_sens = 0
    for _ in range(BOOTSTRAP_SAMPLES):
        draw = rng.choice(groups, size=len(groups), replace=True).tolist()
        sens_l, fa_l = _metrics_on_group_subset(frame, draw, legacy_cfg)
        sens_n, fa_n = _metrics_on_group_subset(frame, draw, new_cfg)
        if not (np.isfinite(fa_l) and np.isfinite(fa_n) and fa_l > 0):
            n_skip_fa += 1
        else:
            ratios.append(float(fa_n / fa_l))
        if not (np.isfinite(sens_l) and np.isfinite(sens_n)):
            n_skip_sens += 1
        else:
            sens_diffs.append(float(sens_n - sens_l))

    def _ci(vals: list[float]) -> tuple[float, float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size == 0:
            return float("nan"), float("nan"), float("nan")
        return (
            float(np.mean(arr)),
            float(np.percentile(arr, 2.5)),
            float(np.percentile(arr, 97.5)),
        )

    r_mean, r_lo, r_hi = _ci(ratios)
    d_mean, d_lo, d_hi = _ci(sens_diffs)
    rows = [
        {
            "metric": "fa_per_hour_ratio_new_over_legacy",
            "mean": r_mean,
            "ci95_low": r_lo,
            "ci95_high": r_hi,
            "n_valid": len(ratios),
            "n_skipped": n_skip_fa,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "n_patient_groups": len(groups),
        },
        {
            "metric": "episode_sensitivity_diff_new_minus_legacy",
            "mean": d_mean,
            "ci95_low": d_lo,
            "ci95_high": d_hi,
            "n_valid": len(sens_diffs),
            "n_skipped": n_skip_sens,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "n_patient_groups": len(groups),
        },
    ]
    return pd.DataFrame(rows)


def plot_pareto(
    oof_grid: pd.DataFrame,
    chosen: dict[str, Any],
    test_rows: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    for family, marker, color in (
        ("legacy", "o", "#1f77b4"),
        ("hysteresis", ".", "#ff7f0e"),
    ):
        sub = oof_grid.loc[oof_grid["family"] == family]
        ax.scatter(
            sub["false_alerts_per_hour"],
            sub["episode_sensitivity"],
            marker=marker,
            c=color,
            alpha=0.35 if family == "hysteresis" else 0.7,
            s=18 if family == "hysteresis" else 40,
            label=f"OOF {family}",
        )

    for fam_key, star_color in (("legacy", "black"), ("hysteresis", "red")):
        block = chosen[fam_key]
        cfg = config_from_chosen(block)
        ax.scatter(
            [cfg["oof_false_alerts_per_hour"]],
            [cfg["oof_episode_sensitivity"]],
            marker="*",
            s=220,
            c=star_color,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
            label=f"OOF chosen {fam_key}",
        )

    for _, row in test_rows.iterrows():
        ax.scatter(
            [row["false_alerts_per_hour"]],
            [row["episode_sensitivity"]],
            marker="D",
            s=80,
            c="green" if row["family"] == "legacy" else "purple",
            zorder=6,
            label=f"test {row['family']}",
        )

    ax.axhline(SENS_FLOOR, color="gray", linestyle="--", linewidth=1, label="sens ≥ 0.70")
    ax.set_xlabel("False alerts / hour (replayed record time)")
    ax.set_ylabel("Episode sensitivity")
    ax.set_title("Alarm Pareto: legacy vs hysteresis")
    ax.legend(loc="best", fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def phase_oof(out_dir: Path) -> dict[str, Any]:
    if not SELECTION_RULE.exists():
        raise FileNotFoundError(f"Missing selection rule: {SELECTION_RULE}")
    logger.info("Loading OOF windows + verifying vs seed 42")
    oof = load_prepared(WINDOWS_OOF, SEED42_OOF, label="oof")
    logger.info("Running OOF grid (legacy + hysteresis)")
    grid = run_oof_grid(oof)
    grid_path = out_dir / "grid_oof.csv"
    grid.to_csv(grid_path, index=False)
    logger.info("Wrote %s (%d rows)", grid_path, len(grid))

    chosen = {
        "selection_rule": str(SELECTION_RULE).replace("\\", "/"),
        "sens_floor": SENS_FLOOR,
        "selected_before_test_evaluation": True,
        "legacy": select_family(grid, "legacy"),
        "hysteresis": select_family(grid, "hysteresis"),
    }
    chosen_path = out_dir / "chosen_configs.json"
    chosen_path.write_text(json.dumps(chosen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s", chosen_path)
    return chosen


def phase_test(out_dir: Path) -> None:
    chosen_path = out_dir / "chosen_configs.json"
    if not chosen_path.exists():
        raise FileNotFoundError("chosen_configs.json missing — run --phase oof first")
    chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    if not chosen.get("selected_before_test_evaluation"):
        raise RuntimeError("chosen_configs.json not marked selected_before_test_evaluation")

    logger.info("Loading test windows + verifying vs seed 42")
    test = load_prepared(WINDOWS_TEST, SEED42_TEST, label="test")
    legacy_cfg = config_from_chosen(chosen["legacy"])
    hyst_cfg = config_from_chosen(chosen["hysteresis"])

    test_rows = pd.DataFrame(
        [
            eval_chosen_on_frame(test, split="test", cfg=legacy_cfg),
            eval_chosen_on_frame(test, split="test", cfg=hyst_cfg),
        ]
    )
    # Annotate whether constraint was met at selection time.
    test_rows["oof_selected"] = [
        bool(chosen["legacy"].get("selected")),
        bool(chosen["hysteresis"].get("selected")),
    ]
    test_path = out_dir / "test_eval.csv"
    test_rows.to_csv(test_path, index=False)
    logger.info("Wrote %s", test_path)

    logger.info("Paired patient bootstrap (1000)")
    boot = run_bootstrap(test, legacy_cfg=legacy_cfg, new_cfg=hyst_cfg)
    boot_path = out_dir / "bootstrap.csv"
    boot.to_csv(boot_path, index=False)
    logger.info("Wrote %s", boot_path)

    oof_grid = pd.read_csv(out_dir / "grid_oof.csv")
    plot_pareto(oof_grid, chosen, test_rows, out_dir / "pareto.png")
    logger.info("Wrote %s", out_dir / "pareto.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("oof", "test", "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in {"oof", "all"}:
        phase_oof(args.out_dir)
    if args.phase in {"test", "all"}:
        phase_test(args.out_dir)


if __name__ == "__main__":
    main()
