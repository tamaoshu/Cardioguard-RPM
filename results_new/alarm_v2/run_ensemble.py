"""Session 8 experiment B: 5-seed ensemble + temperature calibration (offline).

Phases:
  select — verify seed keys, fit T and thresholds on OOF only → ensemble_thresholds.json
  eval   — OOF+test metrics, ECE, reliability, bootstrap (requires ensemble_thresholds.json)
  all    — select then eval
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
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import calibrate_thresholds, predict_with_thresholds  # noqa: E402

logger = logging.getLogger(__name__)

OUT_DIR = Path("results_new/alarm_v2")
RUNS = Path("results_new/ablation/runs/no_attention")
SEEDS = (42, 43, 44, 45, 46)
FINAL_TAU = 0.10
FINAL_NOISE = 0.70
N_BINS = 15
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261212
PROB_EPS = 1e-12


def _load_seed(seed: int, split: str) -> pd.DataFrame:
    path = RUNS / f"seed_{seed}" / f"{split}_predictions.parquet"
    frame = pd.read_parquet(path)
    required = {
        "record_id",
        "patient_group",
        "window_start",
        "fs",
        "y_true",
        "p_normal",
        "p_arr",
        "p_noise",
    }
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"{path} lacks {sorted(missing)}")
    return frame


def verify_seed_keys(split: str) -> list[pd.DataFrame]:
    frames = [_load_seed(s, split) for s in SEEDS]
    base = frames[0]
    for seed, frame in zip(SEEDS[1:], frames[1:], strict=True):
        same_keys = base[["record_id", "window_start"]].reset_index(drop=True).equals(
            frame[["record_id", "window_start"]].reset_index(drop=True)
        )
        if not same_keys:
            raise RuntimeError(
                f"{split}: seed {seed} keys (record_id, window_start) differ from seed 42"
            )
        if not np.array_equal(base["y_true"].to_numpy(), frame["y_true"].to_numpy()):
            raise RuntimeError(f"{split}: seed {seed} y_true differs from seed 42")
    logger.info("%s: seed keys identical for %s", split, list(SEEDS))
    return frames


def probs_matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            frame["p_normal"].to_numpy(dtype=np.float64),
            frame["p_arr"].to_numpy(dtype=np.float64),
            frame["p_noise"].to_numpy(dtype=np.float64),
        ]
    )


def average_ensemble(frames: Sequence[pd.DataFrame]) -> np.ndarray:
    stacked = np.stack([probs_matrix(f) for f in frames], axis=0)
    mean = stacked.mean(axis=0)
    denom = mean.sum(axis=1, keepdims=True)
    denom = np.clip(denom, PROB_EPS, None)
    return mean / denom


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    p = np.clip(probs, PROB_EPS, None)
    logits = np.log(p) / float(temperature)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true.astype(int)], PROB_EPS, 1.0)
    return float(-np.mean(np.log(p)))


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    n, k = probs.shape
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), y_true.astype(int)] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def ece_maxprob(y_true: np.ndarray, probs: np.ndarray, *, n_bins: int = N_BINS) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true.astype(int)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        acc = float(correct[mask].mean())
        avg_conf = float(conf[mask].mean())
        total += (mask.sum() / n) * abs(acc - avg_conf)
    return float(total)


def reliability_bins(
    y_true: np.ndarray, probs: np.ndarray, *, n_bins: int = N_BINS
) -> pd.DataFrame:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true.astype(int)).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        count = int(mask.sum())
        rows.append(
            {
                "bin": i,
                "lo": float(lo),
                "hi": float(hi),
                "count": count,
                "avg_confidence": float(conf[mask].mean()) if count else float("nan"),
                "accuracy": float(correct[mask].mean()) if count else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> float:
    def objective(t: float) -> float:
        return nll(y_true, apply_temperature(probs, t))

    result = minimize_scalar(objective, bounds=(0.05, 5.0), method="bounded")
    if not result.success:
        raise RuntimeError(f"Temperature fit failed: {result.message}")
    return float(result.x)


def metrics_block(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    tau: float,
    noise_tau: float,
) -> dict[str, float]:
    preds = predict_with_thresholds(probs, tau=tau, noise_threshold=noise_tau)
    from analyze_ablation import _metrics

    base = _metrics(y_true, preds, probs)
    return {
        "macro_f1": float(base["macro_f1"]),
        "macro_auc": float(base["macro_auc"]),
        "recall_normal": float(base["recall_normal"]),
        "recall_arrhythmia": float(base["recall_arrhythmia"]),
        "recall_noise": float(base["recall_noise"]),
        "brier": brier_multiclass(y_true, probs),
        "nll": nll(y_true, probs),
        "ece": ece_maxprob(y_true, probs),
        "tau_arrhythmia": float(tau),
        "tau_noise": float(noise_tau),
    }


def phase_select(out_dir: Path) -> dict[str, Any]:
    rule = out_dir / "selection_rule_B.md"
    if not rule.exists():
        raise FileNotFoundError(rule)

    oof_frames = verify_seed_keys("oof")
    # Also verify test keys early (no metrics yet).
    verify_seed_keys("test")

    y_oof = oof_frames[0]["y_true"].to_numpy(dtype=np.int64)
    ens_oof = average_ensemble(oof_frames)
    tau_ens, noise_ens, summary_ens = calibrate_thresholds(y_oof, ens_oof)
    t_star = fit_temperature(y_oof, ens_oof)
    cal_oof = apply_temperature(ens_oof, t_star)
    tau_cal, noise_cal, summary_cal = calibrate_thresholds(y_oof, cal_oof)

    payload = {
        "selected_before_test_evaluation": True,
        "selection_rule": str(rule).replace("\\", "/"),
        "seeds": list(SEEDS),
        "keys_aligned": True,
        "ensemble_raw": {
            "tau_arrhythmia": float(tau_ens),
            "tau_noise": float(noise_ens),
            "summary": {k: float(v) for k, v in summary_ens.items()},
        },
        "temperature": {
            "T": float(t_star),
            "oof_nll": float(nll(y_oof, cal_oof)),
            "method": "minimize_scalar NLL on softmax(log p / T), T in [0.05, 5]",
        },
        "ensemble_calibrated": {
            "tau_arrhythmia": float(tau_cal),
            "tau_noise": float(noise_cal),
            "summary": {k: float(v) for k, v in summary_cal.items()},
        },
        "seed42_final_thresholds": {
            "tau_arrhythmia": FINAL_TAU,
            "tau_noise": FINAL_NOISE,
            "note": "used for variants (a) and (b) only",
        },
    }
    path = out_dir / "ensemble_thresholds.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Wrote %s (T=%.4f)", path, t_star)
    return payload


def _mean_seed_metrics(
    frames: Sequence[pd.DataFrame], *, tau: float, noise_tau: float
) -> dict[str, float]:
    metrics = [
        metrics_block(
            f["y_true"].to_numpy(dtype=np.int64),
            probs_matrix(f),
            tau=tau,
            noise_tau=noise_tau,
        )
        for f in frames
    ]
    keys = [
        "macro_f1",
        "macro_auc",
        "recall_normal",
        "recall_arrhythmia",
        "recall_noise",
        "brier",
        "nll",
        "ece",
    ]
    out = {k: float(np.mean([m[k] for m in metrics])) for k in keys}
    out["tau_arrhythmia"] = float(tau)
    out["tau_noise"] = float(noise_tau)
    return out


def evaluate_split(
    frames: Sequence[pd.DataFrame],
    *,
    split: str,
    thresholds: dict[str, Any],
) -> list[dict[str, Any]]:
    y = frames[0]["y_true"].to_numpy(dtype=np.int64)
    ens = average_ensemble(frames)
    t_star = float(thresholds["temperature"]["T"])
    cal = apply_temperature(ens, t_star)

    a = metrics_block(y, probs_matrix(frames[0]), tau=FINAL_TAU, noise_tau=FINAL_NOISE)
    b = _mean_seed_metrics(frames, tau=FINAL_TAU, noise_tau=FINAL_NOISE)
    c = metrics_block(
        y,
        ens,
        tau=float(thresholds["ensemble_raw"]["tau_arrhythmia"]),
        noise_tau=float(thresholds["ensemble_raw"]["tau_noise"]),
    )
    d = metrics_block(
        y,
        cal,
        tau=float(thresholds["ensemble_calibrated"]["tau_arrhythmia"]),
        noise_tau=float(thresholds["ensemble_calibrated"]["tau_noise"]),
    )

    rows = []
    for name, block in (
        ("seed42", a),
        ("mean_of_5_seeds", b),
        ("ensemble", c),
        ("ensemble_calibrated", d),
    ):
        rows.append({"split": split, "variant": name, **block})
    return rows


def bootstrap_ensemble_vs_mean(
    test_frames: Sequence[pd.DataFrame],
    *,
    thresholds: dict[str, Any],
) -> pd.DataFrame:
    base = test_frames[0]
    groups = sorted(base["patient_group"].astype(str).unique())
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    group_to_idx = {
        g: np.where(base["patient_group"].astype(str).to_numpy() == g)[0]
        for g in groups
    }

    tau_ens = float(thresholds["ensemble_raw"]["tau_arrhythmia"])
    noise_ens = float(thresholds["ensemble_raw"]["tau_noise"])
    ens_probs = average_ensemble(test_frames)
    seed_probs = [probs_matrix(f) for f in test_frames]
    y_all = base["y_true"].to_numpy(dtype=np.int64)

    diffs_f1: list[float] = []
    diffs_auc: list[float] = []
    n_skip = 0
    for _ in range(BOOTSTRAP_SAMPLES):
        draw = rng.choice(groups, size=len(groups), replace=True)
        idx_parts = [group_to_idx[g] for g in draw]
        idx = np.concatenate(idx_parts)
        if idx.size == 0:
            n_skip += 1
            continue
        y = y_all[idx]
        # (б): mean of per-seed metrics
        seed_f1 = []
        seed_auc = []
        for sp in seed_probs:
            m = metrics_block(y, sp[idx], tau=FINAL_TAU, noise_tau=FINAL_NOISE)
            seed_f1.append(m["macro_f1"])
            seed_auc.append(m["macro_auc"])
        b_f1 = float(np.mean(seed_f1))
        b_auc = float(np.mean(seed_auc))
        # (в): ensemble
        c = metrics_block(y, ens_probs[idx], tau=tau_ens, noise_tau=noise_ens)
        diffs_f1.append(float(c["macro_f1"] - b_f1))
        diffs_auc.append(float(c["macro_auc"] - b_auc))

    def pack(metric: str, vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "metric": metric,
            "mean": float(np.mean(arr)) if arr.size else float("nan"),
            "ci95_low": float(np.percentile(arr, 2.5)) if arr.size else float("nan"),
            "ci95_high": float(np.percentile(arr, 97.5)) if arr.size else float("nan"),
            "n_valid": int(arr.size),
            "n_skipped": int(n_skip),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "n_patient_groups": len(groups),
            "comparison": "ensemble_minus_mean_of_5_seeds",
        }

    return pd.DataFrame(
        [
            pack("macro_f1_diff", diffs_f1),
            pack("macro_auc_diff", diffs_auc),
        ]
    )


def plot_reliability(
    oof_frames: Sequence[pd.DataFrame],
    test_frames: Sequence[pd.DataFrame],
    thresholds: dict[str, Any],
    out_path: Path,
) -> pd.DataFrame:
    t_star = float(thresholds["temperature"]["T"])
    cal_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, split, frames in (
        (axes[0], "oof", oof_frames),
        (axes[1], "test", test_frames),
    ):
        y = frames[0]["y_true"].to_numpy(dtype=np.int64)
        variants = {
            "seed42": probs_matrix(frames[0]),
            "ensemble": average_ensemble(frames),
            "ensemble_calibrated": apply_temperature(average_ensemble(frames), t_star),
        }
        for name, probs in variants.items():
            bins = reliability_bins(y, probs)
            bins.insert(0, "split", split)
            bins.insert(1, "variant", name)
            cal_rows.append(bins)
            mask = bins["count"] > 0
            ax.plot(
                bins.loc[mask, "avg_confidence"],
                bins.loc[mask, "accuracy"],
                marker="o",
                label=name,
            )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="ideal")
        ax.set_title(split)
        ax.set_xlabel("confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("accuracy")
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle("Reliability diagrams")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return pd.concat(cal_rows, ignore_index=True)


def phase_eval(out_dir: Path) -> None:
    thr_path = out_dir / "ensemble_thresholds.json"
    if not thr_path.exists():
        raise FileNotFoundError("ensemble_thresholds.json missing — run --phase select")
    thresholds = json.loads(thr_path.read_text(encoding="utf-8"))
    if not thresholds.get("selected_before_test_evaluation"):
        raise RuntimeError("thresholds not frozen before test")

    oof_frames = verify_seed_keys("oof")
    test_frames = verify_seed_keys("test")

    rows = evaluate_split(oof_frames, split="oof", thresholds=thresholds)
    rows.extend(evaluate_split(test_frames, split="test", thresholds=thresholds))
    metrics_path = out_dir / "ensemble_metrics.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    logger.info("Wrote %s", metrics_path)

    cal_bins = plot_reliability(
        oof_frames, test_frames, thresholds, out_dir / "reliability.png"
    )
    cal_path = out_dir / "calibration.csv"
    cal_bins.to_csv(cal_path, index=False)
    logger.info("Wrote %s and reliability.png", cal_path)

    boot = bootstrap_ensemble_vs_mean(test_frames, thresholds=thresholds)
    boot_path = out_dir / "ensemble_bootstrap.csv"
    boot.to_csv(boot_path, index=False)
    logger.info("Wrote %s", boot_path)

    # Also persist calibrated ensemble parquet for alarm B2 (OOF+test).
    for split, frames in (("oof", oof_frames), ("test", test_frames)):
        base = frames[0][
            ["record_id", "patient_group", "window_start", "fs", "y_true"]
        ].copy()
        cal = apply_temperature(
            average_ensemble(frames), float(thresholds["temperature"]["T"])
        )
        base["p_normal"] = cal[:, 0]
        base["p_arr"] = cal[:, 1]
        base["p_noise"] = cal[:, 2]
        out_p = out_dir / f"ensemble_calibrated_{split}.parquet"
        base.to_parquet(out_p, index=False)
        logger.info("Wrote %s", out_p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("select", "eval", "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in {"select", "all"}:
        phase_select(args.out_dir)
    if args.phase in {"eval", "all"}:
        phase_eval(args.out_dir)


if __name__ == "__main__":
    main()
