from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_alarms import (
    BASELINE_K,
    BASELINE_SQI_MODE,
    BASELINE_THETA,
    BOOTSTRAP_SAMPLES_DEFAULT,
    BOOTSTRAP_SEED_DEFAULT,
    DEFAULT_MERGE_GAP_SEC,
    STEP_SEC,
    _bundle_group_stats,
    prepare_frame,
    replay_bundles_for_frame,
    summarize_event_replay,
)

logger = logging.getLogger(__name__)

DEFAULT_BAND_DIR = ROOT / "results_new" / "band"
SEEDS = (42, 43, 44, 45, 46)
THETA_GRID_FINE = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
K_GRID = (1, 2, 3)
FIXED_BUDGETS = (2.0, 3.0, 4.0, 5.0)


def _load_thresholds(variant_dir: Path) -> tuple[float, float]:
    sel = json.loads((variant_dir / "selection.json").read_text(encoding="utf-8"))
    thr = sel["thresholds"]
    return float(thr["tau_afib"]), float(thr["tau_noise"])


def _load_frames(variant_dir: Path, split: str, tau: float, noise_thr: float) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for s in SEEDS:
        raw = pd.read_parquet(variant_dir / "runs" / f"seed_{s}" / f"{split}_predictions.parquet")
        out[s] = prepare_frame(raw, tau_arr=tau, tau_noise=noise_thr)
    return out


def _pareto_interpolate_sensitivity(fe_arr: np.ndarray, sens_arr: np.ndarray, budget: float) -> float:
    """Upper-envelope non-decreasing Pareto frontier interpolation of sensitivity at exact FE/h=budget."""
    order = np.argsort(fe_arr, kind="mergesort")
    fe_s = fe_arr[order]
    se_s = sens_arr[order]
    # Build monotone non-decreasing envelope
    env_fe: list[float] = []
    env_se: list[float] = []
    best = -1.0
    for f, s in zip(fe_s, se_s):
        if s > best:
            best = float(s)
            env_fe.append(float(f))
            env_se.append(best)
    if not env_fe:
        return float("nan")
    if budget < env_fe[0] or budget > env_fe[-1]:
        return float("nan")
    return float(np.interp(budget, env_fe, env_se))


def _mean_metrics_over_seeds(
    stats_by_seed: dict[int, dict[str, np.ndarray]],
    counts: np.ndarray,
) -> tuple[float, float]:
    sens_list: list[float] = []
    fe_list: list[float] = []
    for s in SEEDS:
        g = stats_by_seed[s]
        ep = float(np.dot(counts, g["n_episodes"]))
        det = float(np.dot(counts, g["n_detected"]))
        fe = float(np.dot(counts, g["n_false_events"]))
        h = float(np.dot(counts, g["hours"]))
        sens_list.append(det / ep if ep > 0 else float("nan"))
        fe_list.append(fe / h if h > 0 else float("nan"))
    return float(np.mean(sens_list)), float(np.mean(fe_list))


def _bootstrap_pair(
    stats_a: dict[int, dict[str, np.ndarray]],
    stats_b: dict[int, dict[str, np.ndarray]],
    *,
    groups: list[str],
    n_boot: int,
    seed: int,
    comparison: str,
    split: str,
    label_a: str,
    label_b: str,
    budget: float | None = None,
) -> list[dict[str, object]]:
    m = len(groups)
    ones = np.ones(m, dtype=np.float64)
    sa_pt, fa_pt = _mean_metrics_over_seeds(stats_a, ones)
    sb_pt, fb_pt = _mean_metrics_over_seeds(stats_b, ones)

    rng = np.random.default_rng(seed)
    d_sens = np.empty(n_boot, dtype=np.float64)
    d_fe = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m).astype(np.float64)
        sa, fa = _mean_metrics_over_seeds(stats_a, counts)
        sb, fb = _mean_metrics_over_seeds(stats_b, counts)
        d_sens[b] = sa - sb
        d_fe[b] = fa - fb

    rows: list[dict[str, object]] = []
    for metric, pt, arr in (
        ("delta_episode_sensitivity", sa_pt - sb_pt, d_sens),
        ("delta_false_events_per_hour", fa_pt - fb_pt, d_fe),
    ):
        finite = arr[np.isfinite(arr)]
        lo, hi = np.quantile(finite, [0.025, 0.975]) if finite.size else (float("nan"), float("nan"))
        inc_zero = bool(lo <= 0.0 <= hi) if finite.size else True
        rows.append(
            {
                "comparison": comparison,
                "split": split,
                "budget_fe_per_h": budget,
                "point_a": label_a,
                "point_b": label_b,
                "metric": metric,
                "n_patient_groups": m,
                "n_boot": n_boot,
                "seed": seed,
                "val_a_mean_5seeds": sa_pt if "sensitivity" in metric else fa_pt,
                "val_b_mean_5seeds": sb_pt if "sensitivity" in metric else fb_pt,
                "point_estimate": float(pt),
                "bootstrap_mean": float(np.mean(finite)) if finite.size else float("nan"),
                "ci_low_95": float(lo),
                "ci_high_95": float(hi),
                "includes_null": inc_zero,
                "verdict": "перевагу не доведено" if inc_zero else ("вище A" if lo > 0 else "вище B"),
            }
        )
    return rows


def run_iso_fa(band_dir: Path, n_boot: int, boot_seed: int) -> None:
    out_dir = band_dir / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    b8_dir = band_dir / "B8"
    b40_dir = band_dir / "B40"
    b8_tau, b8_noise = _load_thresholds(b8_dir)
    b40_tau, b40_noise = _load_thresholds(b40_dir)

    frames = {
        "B8": {
            "oof": _load_frames(b8_dir, "oof", b8_tau, b8_noise),
            "test": _load_frames(b8_dir, "test", b8_tau, b8_noise),
        },
        "B40": {
            "oof": _load_frames(b40_dir, "oof", b40_tau, b40_noise),
            "test": _load_frames(b40_dir, "test", b40_tau, b40_noise),
        },
    }

    groups_by_split = {
        split: sorted(frames["B8"][split][SEEDS[0]]["patient_group"].astype(str).unique())
        for split in ("oof", "test")
    }

    # Cache per-patient-group stats for every (variant, split, theta, k, seed)
    cache: dict[tuple[str, str, float, int], dict[int, dict[str, np.ndarray]]] = {}
    grid_rows: list[dict[str, object]] = []

    for variant in ("B8", "B40"):
        for split in ("oof", "test"):
            groups = groups_by_split[split]
            for th in THETA_GRID_FINE:
                for k in K_GRID:
                    by_seed: dict[int, dict[str, np.ndarray]] = {}
                    for s in SEEDS:
                        pg, bundles = replay_bundles_for_frame(
                            frames[variant][split][s],
                            theta=float(th),
                            k=int(k),
                            sqi_mode=BASELINE_SQI_MODE,
                            step_sec=STEP_SEC,
                        )
                        by_seed[s] = _bundle_group_stats(
                            pg,
                            bundles,
                            groups,
                            merge_gap_sec=DEFAULT_MERGE_GAP_SEC,
                            step_sec=STEP_SEC,
                        )
                        stats = summarize_event_replay(
                            bundles,
                            k=int(k),
                            merge_gap_sec=DEFAULT_MERGE_GAP_SEC,
                            step_sec=STEP_SEC,
                        )
                        grid_rows.append(
                            {
                                "variant": variant,
                                "split": split,
                                "theta": float(th),
                                "k": int(k),
                                "seed": int(s),
                                "episode_sensitivity": float(stats["episode_sensitivity"]),
                                "false_events_per_hour": float(stats["false_events_per_hour"]),
                                "false_alerts_per_hour": float(stats["false_alerts_per_hour"]),
                                "n_alerts": int(stats["n_alerts"]),
                                "n_events": int(stats["n_events"]),
                                "n_false_events": int(stats["n_false_events"]),
                                "latency_median_sec": float(stats["latency_median_sec"]),
                                "latency_p90_sec": float(stats["latency_p90_sec"]),
                            }
                        )
                    cache[(variant, split, float(th), int(k))] = by_seed

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(out_dir / "iso_fa_grid_per_seed.csv", index=False)

    mean_grid = (
        grid_df.groupby(["variant", "split", "theta", "k"], as_index=False)[
            [
                "episode_sensitivity",
                "false_events_per_hour",
                "false_alerts_per_hour",
                "n_alerts",
                "n_events",
                "n_false_events",
                "latency_median_sec",
                "latency_p90_sec",
            ]
        ]
        .agg(["mean", "std"])
    )
    mean_grid.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in mean_grid.columns]
    mean_grid.to_csv(out_dir / "iso_fa_grid.csv", index=False)

    def _oof_sub(variant: str) -> pd.DataFrame:
        return mean_grid[(mean_grid["variant"] == variant) & (mean_grid["split"] == "oof")].copy()

    # 1. Per-model own operating point (OOF, sens >= own baseline(0.70, 2) -> min FE/h -> max sens -> min K -> max theta)
    own_opt: dict[str, dict[str, float | int]] = {}
    for variant in ("B8", "B40"):
        sub = _oof_sub(variant)
        base = sub[np.isclose(sub["theta"], BASELINE_THETA) & (sub["k"] == BASELINE_K)].iloc[0]
        base_sens = float(base["episode_sensitivity_mean"])
        cand = sub[sub["episode_sensitivity_mean"] >= base_sens - 1e-12]
        chosen = cand.sort_values(
            by=["false_events_per_hour_mean", "episode_sensitivity_mean", "k", "theta"],
            ascending=[True, False, True, False],
            kind="mergesort",
        ).iloc[0]
        own_opt[variant] = {
            "theta": float(chosen["theta"]),
            "k": int(chosen["k"]),
            "k_live": int((int(chosen["k"]) - 1) * 2 + 1),
            "oof_base_sens": base_sens,
            "oof_base_fe_per_h": float(base["false_events_per_hour_mean"]),
            "oof_sens_mean": float(chosen["episode_sensitivity_mean"]),
            "oof_fe_per_h_mean": float(chosen["false_events_per_hour_mean"]),
        }

    fe_base_b8 = float(own_opt["B8"]["oof_base_fe_per_h"])
    budgets = [*FIXED_BUDGETS, round(fe_base_b8, 4)]

    # 2. Equal FE/h budget selection (OOF only) + paired 5-seed bootstrap
    budget_selections: dict[str, dict[str, dict[str, float | int] | None]] = {}
    boot_rows: list[dict[str, object]] = []

    # Own-opt B40 vs B8
    th8_o, k8_o = float(own_opt["B8"]["theta"]), int(own_opt["B8"]["k"])
    th40_o, k40_o = float(own_opt["B40"]["theta"]), int(own_opt["B40"]["k"])
    for split in ("oof", "test"):
        boot_rows.extend(
            _bootstrap_pair(
                cache[("B40", split, th40_o, k40_o)],
                cache[("B8", split, th8_o, k8_o)],
                groups=groups_by_split[split],
                n_boot=n_boot,
                seed=boot_seed,
                comparison="B40_own_opt_minus_B8_own_opt",
                split=split,
                label_a=f"theta={th40_o:.2f},K={k40_o}",
                label_b=f"theta={th8_o:.2f},K={k8_o}",
            )
        )

    for budget in budgets:
        key = f"{budget:.4f}"
        picked: dict[str, dict[str, float | int] | None] = {}
        for variant in ("B8", "B40"):
            sub = _oof_sub(variant)
            feas = sub[sub["false_events_per_hour_mean"] <= float(budget) + 1e-12]
            if feas.empty:
                picked[variant] = None
                continue
            row = feas.sort_values(
                by=["episode_sensitivity_mean", "false_events_per_hour_mean", "k", "theta"],
                ascending=[False, True, True, False],
                kind="mergesort",
            ).iloc[0]
            picked[variant] = {
                "theta": float(row["theta"]),
                "k": int(row["k"]),
                "oof_sens_mean": float(row["episode_sensitivity_mean"]),
                "oof_fe_per_h_mean": float(row["false_events_per_hour_mean"]),
            }
        budget_selections[key] = picked
        if picked["B8"] is not None and picked["B40"] is not None:
            th8, k8 = float(picked["B8"]["theta"]), int(picked["B8"]["k"])
            th40, k40 = float(picked["B40"]["theta"]), int(picked["B40"]["k"])
            for split in ("oof", "test"):
                boot_rows.extend(
                    _bootstrap_pair(
                        cache[("B40", split, th40, k40)],
                        cache[("B8", split, th8, k8)],
                        groups=groups_by_split[split],
                        n_boot=n_boot,
                        seed=boot_seed,
                        comparison="B40_minus_B8_budget_fe",
                        split=split,
                        label_a=f"theta={th40:.2f},K={k40}",
                        label_b=f"theta={th8:.2f},K={k8}",
                        budget=float(budget),
                    )
                )

    # 3. Continuous Pareto-frontier interpolated sensitivity at exact equal FE/h (OOF & test)
    pareto_rows: list[dict[str, object]] = []
    all_pts = [(float(th), int(k)) for th in THETA_GRID_FINE for k in K_GRID]
    for split in ("oof", "test"):
        groups = groups_by_split[split]
        m = len(groups)
        ones = np.ones(m, dtype=np.float64)
        rng = np.random.default_rng(boot_seed)
        draws = [np.bincount(rng.integers(0, m, size=m), minlength=m).astype(np.float64) for _ in range(n_boot)]

        fe_pt: dict[str, np.ndarray] = {}
        se_pt: dict[str, np.ndarray] = {}
        for variant in ("B8", "B40"):
            fes, ses = [], []
            for th, k in all_pts:
                s_val, f_val = _mean_metrics_over_seeds(cache[(variant, split, th, k)], ones)
                fes.append(f_val)
                ses.append(s_val)
            fe_pt[variant] = np.asarray(fes)
            se_pt[variant] = np.asarray(ses)

        # Precompute per-draw curves for exact paired bootstrap
        for budget in FIXED_BUDGETS:
            sa_pt = _pareto_interpolate_sensitivity(fe_pt["B40"], se_pt["B40"], budget)
            sb_pt = _pareto_interpolate_sensitivity(fe_pt["B8"], se_pt["B8"], budget)
            diffs: list[float] = []
            for counts in draws:
                vals: dict[str, float] = {}
                for variant in ("B8", "B40"):
                    fes = np.empty(len(all_pts), dtype=np.float64)
                    ses = np.empty(len(all_pts), dtype=np.float64)
                    for idx, (th, k) in enumerate(all_pts):
                        sv, fv = _mean_metrics_over_seeds(cache[(variant, split, th, k)], counts)
                        fes[idx] = fv
                        ses[idx] = sv
                    vals[variant] = _pareto_interpolate_sensitivity(fes, ses, budget)
                if np.isfinite(vals["B40"]) and np.isfinite(vals["B8"]):
                    diffs.append(vals["B40"] - vals["B8"])
            if diffs:
                lo, hi = np.quantile(diffs, [0.025, 0.975])
                inc_zero = bool(lo <= 0.0 <= hi)
            else:
                lo = hi = float("nan")
                inc_zero = True
            pareto_rows.append(
                {
                    "split": split,
                    "budget_fe_per_h": float(budget),
                    "b8_pareto_sens": sb_pt,
                    "b40_pareto_sens": sa_pt,
                    "delta_b40_minus_b8": sa_pt - sb_pt,
                    "n_valid_boot": len(diffs),
                    "n_boot": n_boot,
                    "ci_low_95": float(lo),
                    "ci_high_95": float(hi),
                    "includes_null": inc_zero,
                    "verdict": "перевагу не доведено" if inc_zero else ("вище B40" if lo > 0 else "вище B8"),
                }
            )

    pd.DataFrame(boot_rows).to_csv(out_dir / "iso_fa_bootstrap.csv", index=False)
    pd.DataFrame(pareto_rows).to_csv(out_dir / "iso_fa_pareto_interp.csv", index=False)

    summary = {
        "rule_file": "docs/evaluation/band_operating_point_rule.md",
        "seeds": list(SEEDS),
        "theta_grid": list(THETA_GRID_FINE),
        "k_grid": list(K_GRID),
        "merge_gap_sec": DEFAULT_MERGE_GAP_SEC,
        "classifier_thresholds": {
            "B8": {"tau_arr": b8_tau, "tau_noise": b8_noise},
            "B40": {"tau_arr": b40_tau, "tau_noise": b40_noise},
        },
        "own_optimal_points_oof": own_opt,
        "budget_selections_oof": budget_selections,
        "n_boot": n_boot,
        "boot_seed": boot_seed,
    }
    (out_dir / "iso_fa_selected_points.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    logger.info("Wrote iso-FA/h outputs to %s", out_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Per-model (theta, K) & 5-seed iso-FA/h comparison for B8 vs B40.")
    p.add_argument("--band-dir", type=Path, default=DEFAULT_BAND_DIR)
    p.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES_DEFAULT)
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED_DEFAULT)
    args = p.parse_args()
    run_iso_fa(args.band_dir, args.bootstrap_samples, args.bootstrap_seed)


if __name__ == "__main__":
    main()
