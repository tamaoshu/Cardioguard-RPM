from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_alarms import (
    BASELINE_K,
    BASELINE_SQI_MODE,
    BASELINE_THETA,
    DEFAULT_MERGE_GAP_SEC,
    bootstrap_event_comparison,
    evaluate_event_grid_on_frame,
    filter_source,
    prepare_frame,
)
from train import NUM_CLASSES, predict_with_thresholds, selection_score

logger = logging.getLogger(__name__)

DEFAULT_BAND_DIR = ROOT / "results_new" / "band"
DEFAULT_BREF_RUNS = (
    ROOT / "private" / "review-2026-12" / "results_new" / "ablation" / "runs" / "no_attention"
)
DEFAULT_OP_FILE = ROOT / "results_new" / "alarm_events" / "operating_point_events.json"
SEEDS = (42, 43, 44, 45, 46)
SOURCES = ("all", "MIT-BIH", "AFDB")
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261212


def _add_source(frame: pd.DataFrame) -> pd.DataFrame:
    if "source" in frame.columns:
        return frame
    from eval_alarms import record_source

    out = frame.copy()
    out["source"] = [record_source(int(r)) for r in out["record_id"]]
    return out


def _probs(frame: pd.DataFrame) -> np.ndarray:
    return frame[["p_normal", "p_arr", "p_noise"]].to_numpy(dtype=np.float64)


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.bincount(3 * y_true + y_pred, minlength=9).reshape(3, 3)


def _metrics_from_cm(cm: np.ndarray) -> dict[str, float]:
    diag = np.diag(cm).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
    pred = cm.sum(axis=0).astype(np.float64)
    rec = np.divide(diag, actual, out=np.zeros(3), where=actual > 0)
    prec = np.divide(diag, pred, out=np.zeros(3), where=pred > 0)
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    return {
        "macro_f1": float(f1.mean()),
        "selection_score": float(0.5 * rec.mean() + 0.5 * rec.min()),
        "precision_normal": float(prec[0]),
        "precision_arrhythmia": float(prec[1]),
        "precision_noise": float(prec[2]),
        "recall_normal": float(rec[0]),
        "recall_arrhythmia": float(rec[1]),
        "recall_noise": float(rec[2]),
        "f1_normal": float(f1[0]),
        "f1_arrhythmia": float(f1[1]),
        "f1_noise": float(f1[2]),
        "min_recall": float(rec.min()),
    }


def _compute_metrics(frame: pd.DataFrame, *, rule: str, tau: float, noise_thr: float) -> dict[str, float]:
    y_true = frame["y_true"].to_numpy(dtype=np.int64)
    probs = _probs(frame)
    if rule == "argmax":
        y_pred = probs.argmax(axis=1).astype(np.int64)
    else:
        y_pred = predict_with_thresholds(probs, tau=tau, noise_threshold=noise_thr)
    out = _metrics_from_cm(_confusion(y_true, y_pred))
    if np.unique(y_true).size == NUM_CLASSES:
        out["macro_auc"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    else:
        out["macro_auc"] = float("nan")
    return out


def _paired_bootstrap_cls(
    frames_a: dict[int, pd.DataFrame],
    frames_b: dict[int, pd.DataFrame],
    *,
    rule: str,
    tau_a: float,
    noise_a: float,
    tau_b: float,
    noise_b: float,
    seeds: tuple[int, ...],
    n_boot: int,
    seed: int,
    comparison: str,
    split: str,
    source: str,
) -> list[dict[str, object]]:
    ref = frames_a[seeds[0]]
    groups = sorted(ref["patient_group"].astype(str).unique())
    m = len(groups)
    metrics_keys = (
        "selection_score",
        "macro_f1",
        "recall_normal",
        "recall_arrhythmia",
        "recall_noise",
        "f1_noise",
    )

    cms_a: dict[int, np.ndarray] = {}
    cms_b: dict[int, np.ndarray] = {}
    pts: dict[str, list[float]] = {k: [] for k in metrics_keys}

    for s in seeds:
        fa = frames_a[s]
        fb = frames_b[s]
        id_cols = ["record_id", "patient_group", "window_start", "fs", "y_true"]
        if not fa[id_cols].reset_index(drop=True).equals(fb[id_cols].reset_index(drop=True)):
            raise ValueError(f"Unaligned frames for {comparison} ({split}/{source}/seed={s})")
        ya = fa["y_true"].to_numpy(dtype=np.int64)
        pa = _probs(fa)
        pb = _probs(fb)
        pred_a = pa.argmax(axis=1) if rule == "argmax" else predict_with_thresholds(pa, tau=tau_a, noise_threshold=noise_a)
        pred_b = pb.argmax(axis=1) if rule == "argmax" else predict_with_thresholds(pb, tau=tau_b, noise_threshold=noise_b)
        pg = fa["patient_group"].astype(str).to_numpy()
        cms_a[s] = np.stack([_confusion(ya[pg == g], pred_a[pg == g]) for g in groups])
        cms_b[s] = np.stack([_confusion(ya[pg == g], pred_b[pg == g]) for g in groups])
        ma = _metrics_from_cm(_confusion(ya, pred_a))
        mb = _metrics_from_cm(_confusion(ya, pred_b))
        for k in metrics_keys:
            pts[k].append(ma[k] - mb[k])

    rng = np.random.default_rng(seed)
    boot_diffs = {k: np.empty(n_boot, dtype=np.float64) for k in metrics_keys}
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, m, size=m), minlength=m)
        per_seed = {k: [] for k in metrics_keys}
        for s in seeds:
            ma = _metrics_from_cm(np.tensordot(counts, cms_a[s], axes=(0, 0)))
            mb = _metrics_from_cm(np.tensordot(counts, cms_b[s], axes=(0, 0)))
            for k in metrics_keys:
                per_seed[k].append(ma[k] - mb[k])
        for k in metrics_keys:
            boot_diffs[k][b] = float(np.mean(per_seed[k]))

    rows: list[dict[str, object]] = []
    for k in metrics_keys:
        arr = boot_diffs[k]
        lo, hi = np.quantile(arr, [0.025, 0.975])
        inc_zero = bool(lo <= 0.0 <= hi)
        rows.append(
            {
                "comparison": comparison,
                "split": split,
                "source": source,
                "rule": rule,
                "metric": f"delta_{k}",
                "n_patient_groups": m,
                "n_boot": n_boot,
                "seed": seed,
                "point_estimate": float(np.mean(pts[k])),
                "bootstrap_mean": float(np.mean(arr)),
                "ci_low_95": float(lo),
                "ci_high_95": float(hi),
                "includes_null": inc_zero,
                "verdict": "перевагу не доведено" if inc_zero else ("краще A" if lo > 0 else "краще B"),
            }
        )
    return rows


def _load_variant_frames(variant_dir: Path, split: str, seeds: tuple[int, ...]) -> dict[int, pd.DataFrame]:
    return {
        s: _add_source(pd.read_parquet(variant_dir / "runs" / f"seed_{s}" / f"{split}_predictions.parquet"))
        for s in seeds
    }


def _load_selection_thresholds(variant_dir: Path) -> tuple[float, float]:
    sel = json.loads((variant_dir / "selection.json").read_text(encoding="utf-8"))
    thr = sel["thresholds"]
    return float(thr["tau_afib"]), float(thr["tau_noise"])


def run_analysis(band_dir: Path, bref_runs_dir: Path, op_file: Path) -> None:
    out_dir = band_dir / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    b8_dir = band_dir / "B8"
    b40_dir = band_dir / "B40"
    b8_tau, b8_noise = _load_selection_thresholds(b8_dir)
    b40_tau, b40_noise = _load_selection_thresholds(b40_dir)
    bref_tau, bref_noise = 0.10, 0.70

    b8_oof = _load_variant_frames(b8_dir, "oof", SEEDS)
    b8_test = _load_variant_frames(b8_dir, "test", SEEDS)
    b40_oof = _load_variant_frames(b40_dir, "oof", SEEDS)
    b40_test = _load_variant_frames(b40_dir, "test", SEEDS)

    # 1. Classification metrics across seeds (all, MIT-BIH, AFDB)
    per_seed_rows: list[dict[str, object]] = []
    for variant, frames_map, (tau, noise_thr) in (
        ("B8", {"oof": b8_oof, "test": b8_test}, (b8_tau, b8_noise)),
        ("B40", {"oof": b40_oof, "test": b40_test}, (b40_tau, b40_noise)),
    ):
        for split in ("oof", "test"):
            for source in SOURCES:
                for rule in ("argmax", "calibrated"):
                    for s in SEEDS:
                        sub = filter_source(frames_map[split][s], source)
                        m = _compute_metrics(sub, rule=rule, tau=tau, noise_thr=noise_thr)
                        per_seed_rows.append(
                            {
                                "variant": variant,
                                "split": split,
                                "source": source,
                                "rule": rule,
                                "tau_arr": tau if rule == "calibrated" else None,
                                "tau_noise": noise_thr if rule == "calibrated" else None,
                                "seed": s,
                                **m,
                            }
                        )
    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "band_per_seed_metrics.csv", index=False)

    num_cols = [
        "selection_score",
        "macro_f1",
        "macro_auc",
        "precision_normal",
        "precision_arrhythmia",
        "precision_noise",
        "recall_normal",
        "recall_arrhythmia",
        "recall_noise",
        "f1_normal",
        "f1_arrhythmia",
        "f1_noise",
        "min_recall",
    ]
    summary = (
        per_seed_df.groupby(["variant", "split", "source", "rule"], as_index=False)[num_cols]
        .agg(["mean", "std"])
    )
    summary.columns = [
        "_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns
    ]
    summary.to_csv(out_dir / "band_summary.csv", index=False)

    # 2. Paired patient-group bootstrap B40 - B8
    boot_rows: list[dict[str, object]] = []
    for split, fa_all, fb_all in (("oof", b40_oof, b8_oof), ("test", b40_test, b8_test)):
        for source in SOURCES:
            fa = {s: filter_source(fa_all[s], source) for s in SEEDS}
            fb = {s: filter_source(fb_all[s], source) for s in SEEDS}
            for rule in ("argmax", "calibrated"):
                boot_rows.extend(
                    _paired_bootstrap_cls(
                        fa,
                        fb,
                        rule=rule,
                        tau_a=b40_tau,
                        noise_a=b40_noise,
                        tau_b=b8_tau,
                        noise_b=b8_noise,
                        seeds=SEEDS,
                        n_boot=BOOTSTRAP_SAMPLES,
                        seed=BOOTSTRAP_SEED,
                        comparison="B40_minus_B8",
                        split=split,
                        source=source,
                    )
                )

    # 3. Alarm events comparison (seed 42, calibrated thresholds, G=60s, SQI=none)
    points = [(BASELINE_THETA, BASELINE_K)]
    if op_file.is_file():
        op = json.loads(op_file.read_text(encoding="utf-8"))
        sel_pt = (float(op["theta"]), int(op["k"]))
        if sel_pt not in points:
            points.append(sel_pt)

    alarm_rows: list[dict[str, object]] = []
    alarm_boot_rows: list[dict[str, object]] = []
    b8_oof_s42 = prepare_frame(b8_oof[42], tau_arr=b8_tau, tau_noise=b8_noise)
    b8_test_s42 = prepare_frame(b8_test[42], tau_arr=b8_tau, tau_noise=b8_noise)
    b40_oof_s42 = prepare_frame(b40_oof[42], tau_arr=b40_tau, tau_noise=b40_noise)
    b40_test_s42 = prepare_frame(b40_test[42], tau_arr=b40_tau, tau_noise=b40_noise)

    for variant, frames_s42 in (
        ("B8", {"oof": b8_oof_s42, "test": b8_test_s42}),
        ("B40", {"oof": b40_oof_s42, "test": b40_test_s42}),
    ):
        for split in ("oof", "test"):
            for th, k in points:
                grid = evaluate_event_grid_on_frame(
                    frames_s42[split],
                    split=split,
                    source="all",
                    thetas=(th,),
                    ks=(k,),
                    sqi_modes=(BASELINE_SQI_MODE,),
                    merge_gap_sec=DEFAULT_MERGE_GAP_SEC,
                )
                grid.insert(0, "variant", variant)
                alarm_rows.append(grid)

    for split, f_b8, f_b40 in (("oof", b8_oof_s42, b40_oof_s42), ("test", b8_test_s42, b40_test_s42)):
        for th, k in points:
            alarm_boot_rows.extend(
                bootstrap_event_comparison(
                    f_b8,
                    cand_frame=f_b40,
                    cand_theta=th,
                    cand_k=k,
                    base_theta=th,
                    base_k=k,
                    sqi_mode=BASELINE_SQI_MODE,
                    merge_gap_sec=DEFAULT_MERGE_GAP_SEC,
                    n_boot=BOOTSTRAP_SAMPLES,
                    seed=BOOTSTRAP_SEED,
                    split=split,
                    source="all",
                    label=f"B40_vs_B8_theta{th:.2f}_K{k}",
                )
            )

    alarm_df = pd.concat(alarm_rows, ignore_index=True)
    alarm_df.to_csv(out_dir / "band_alarm_events.csv", index=False)
    pd.DataFrame(alarm_boot_rows).to_csv(out_dir / "band_alarm_bootstrap.csv", index=False)

    # 4. B8 vs B-ref on fixed test (dataset_test_split_v3_f8.npz)
    bref_fixed = {
        s: _add_source(pd.read_parquet(band_dir / "B_ref_on_v3_f8" / f"seed_{s}" / "test_predictions.parquet"))
        for s in SEEDS
    }
    bref_rows: list[dict[str, object]] = []
    for variant, frames, (tau, noise_thr) in (
        ("B_ref_on_v3_f8", bref_fixed, (bref_tau, bref_noise)),
        ("B8_on_v3_f8", b8_test, (b8_tau, b8_noise)),
    ):
        for rule in ("argmax", "calibrated"):
            for s in SEEDS:
                m = _compute_metrics(frames[s], rule=rule, tau=tau, noise_thr=noise_thr)
                bref_rows.append({"variant": variant, "rule": rule, "seed": s, **m})
    bref_df = pd.DataFrame(bref_rows)
    bref_df.to_csv(out_dir / "b8_vs_bref_fixed_test.csv", index=False)

    for rule in ("argmax", "calibrated"):
        boot_rows.extend(
            _paired_bootstrap_cls(
                b8_test,
                bref_fixed,
                rule=rule,
                tau_a=b8_tau,
                noise_a=b8_noise,
                tau_b=bref_tau,
                noise_b=bref_noise,
                seeds=SEEDS,
                n_boot=BOOTSTRAP_SAMPLES,
                seed=BOOTSTRAP_SEED,
                comparison="B8_minus_Bref_on_v3_f8",
                split="test",
                source="all",
            )
        )
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(out_dir / "band_bootstrap.csv", index=False)

    # 5. Evaluate pre-registered B3 rule on OOF
    def _mean_sel(variant: str, rule: str) -> float:
        sub = per_seed_df[
            (per_seed_df["variant"] == variant)
            & (per_seed_df["split"] == "oof")
            & (per_seed_df["source"] == "all")
            & (per_seed_df["rule"] == rule)
        ]
        return float(sub["selection_score"].mean())

    b8_sel_cal = _mean_sel("B8", "calibrated")
    b40_sel_cal = _mean_sel("B40", "calibrated")
    b8_sel_arg = _mean_sel("B8", "argmax")
    b40_sel_arg = _mean_sel("B40", "argmax")

    ref_th, ref_k = points[-1]  # OOF-selected operating point if available, else baseline
    def _ev_row(variant: str) -> pd.Series:
        return alarm_df[
            (alarm_df["variant"] == variant)
            & (alarm_df["split"] == "oof")
            & (np.isclose(alarm_df["theta"], ref_th))
            & (alarm_df["k"] == ref_k)
        ].iloc[0]

    ev_b8 = _ev_row("B8")
    ev_b40 = _ev_row("B40")

    cond_sel = b40_sel_cal > b8_sel_cal
    cond_sens = float(ev_b40["episode_sensitivity"]) >= float(ev_b8["episode_sensitivity"])
    cond_fe = float(ev_b40["false_events_per_hour"]) <= float(ev_b8["false_events_per_hour"])
    passed_all = bool(cond_sel and cond_sens and cond_fe)

    decision = {
        "rule_file": "docs/evaluation/band_selection_rule.md",
        "thresholds": {
            "B8": {"tau_arr": b8_tau, "tau_noise": b8_noise},
            "B40": {"tau_arr": b40_tau, "tau_noise": b40_noise},
            "B_ref": {"tau_arr": bref_tau, "tau_noise": bref_noise},
        },
        "oof_selection_score_argmax": {"B8": b8_sel_arg, "B40": b40_sel_arg},
        "oof_selection_score_calibrated": {"B8": b8_sel_cal, "B40": b40_sel_cal},
        "alarm_point_used": {"theta": ref_th, "k": ref_k, "merge_gap_sec": DEFAULT_MERGE_GAP_SEC},
        "oof_episode_sensitivity": {
            "B8": float(ev_b8["episode_sensitivity"]),
            "B40": float(ev_b40["episode_sensitivity"]),
        },
        "oof_false_events_per_hour": {
            "B8": float(ev_b8["false_events_per_hour"]),
            "B40": float(ev_b40["false_events_per_hour"]),
        },
        "criteria": {
            "higher_mean_oof_selection_score": cond_sel,
            "episode_sensitivity_not_lower": cond_sens,
            "false_events_per_hour_not_higher": cond_fe,
        },
        "b40_recommended": passed_all,
    }
    dec_path = out_dir / "band_decision.json"
    dec_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s (b40_recommended=%s)", dec_path, passed_all)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Analyze B40 vs B8 and B8 vs B-ref band experiments.")
    p.add_argument("--band-dir", type=Path, default=DEFAULT_BAND_DIR)
    p.add_argument("--bref-runs-dir", type=Path, default=DEFAULT_BREF_RUNS)
    p.add_argument("--op-file", type=Path, default=DEFAULT_OP_FILE)
    args = p.parse_args()
    run_analysis(args.band_dir, args.bref_runs_dir, args.op_file)


if __name__ == "__main__":
    main()
