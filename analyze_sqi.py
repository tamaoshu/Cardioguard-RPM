"""SQI audit on FINAL_CONFIG predictions (post-filter vs alternatives)."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt

import preprocess_data as pp
from audit_split import decode_record
from dsp_filter import design_bandpass_sos
from prepare_extended_dataset import (
    AFDB_MAX_SECONDS,
    _resample_to_100,
)
from sqi_analysis import (
    SQI_THRESHOLD,
    alignment_correlation,
    band_power_ratio,
    compute_ksqi,
    compute_sqi_with_clip,
    noise_roc_auc,
    orig_to_start100,
    peak_normalize,
    replay_false_noise_alerts,
    youden_threshold,
)
from train import predict_with_thresholds

logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "Normal", 1: "Arrhythmia", 2: "Noise"}
VARIANT_COLS = (
    "sqi_a_current",
    "sqi_a_band_noclip",
    "sqi_a_adc_clip",
    "sqi_b_raw",
    "sqi_c_qrs",
    "sqi_c_ksqi",
)


@dataclass
class RecordCache:
    raw100: np.ndarray
    filt100: np.ndarray
    fs_orig: int


def _load_mit(raw_dir: Path, record_id: int, sos: np.ndarray) -> RecordCache:
    sig = pp.load_ecg_signal(raw_dir / f"{record_id}.csv")
    raw100 = pp.resample_signal(sig)
    filt100 = sosfiltfilt(sos, raw100).astype(np.float64)
    return RecordCache(raw100=raw100, filt100=filt100, fs_orig=pp.FS_ORIG)


def _load_wfdb(path: Path, sos: np.ndarray, *, max_seconds: float | None) -> RecordCache:
    import wfdb

    record = wfdb.rdrecord(str(path))
    sig = np.asarray(record.p_signal[:, 0], dtype=np.float64)
    if not np.isfinite(sig).all():
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    fs = int(record.fs) if record.fs else 360
    if max_seconds is not None:
        max_samples = int(max_seconds * fs)
        if sig.shape[0] > max_samples:
            sig = sig[:max_samples]
    raw100 = _resample_to_100(sig, fs)
    filt100 = sosfiltfilt(sos, raw100).astype(np.float64)
    return RecordCache(raw100=raw100, filt100=filt100, fs_orig=fs)


def _slice_window(
    cache: RecordCache, window_start: int, fs: int
) -> tuple[np.ndarray, np.ndarray] | None:
    start100 = orig_to_start100(window_start, fs, burn_in=pp.BURN_IN_SAMPLES)
    lo = pp.BURN_IN_SAMPLES + start100
    hi = lo + pp.WINDOW_SAMPLES
    if start100 < 0 or hi > cache.raw100.shape[0] or hi > cache.filt100.shape[0]:
        return None
    return cache.raw100[lo:hi].copy(), cache.filt100[lo:hi].copy()


def _scores_for_windows(
    raw_win: np.ndarray | None,
    filt_win: np.ndarray | None,
    model_x: np.ndarray,
    *,
    is_mixture: bool,
) -> dict[str, float]:
    """Compute SQI variants for one window.

    Production ring-buffer SQI runs after the 0.5–8 Hz filter on peak-normalized
    (~1.5) streams. Offline NPZ windows are ADC-scale, so ``sqi_a_current`` uses
    the same peak-normalize then ``compute_sqi``; ``sqi_a_adc_clip`` shows the
    literal ADC-scale clip artefact.
    """
    out: dict[str, float] = {
        "sqi_a_current": float("nan"),
        "sqi_a_band_noclip": float("nan"),
        "sqi_a_adc_clip": float("nan"),
        "sqi_b_raw": float("nan"),
        "sqi_c_qrs": float("nan"),
        "sqi_c_ksqi": float("nan"),
        "align_corr": float("nan"),
        "signal_source": "model_input_mixture" if is_mixture else "reconstructed_raw",
    }

    if is_mixture or filt_win is None or raw_win is None:
        # Mixture: only model-input X is available (already band-limited + z-scored).
        x = np.asarray(model_x, dtype=np.float64)
        out["signal_source"] = "model_input_mixture" if is_mixture else "model_input_fallback"
        out["sqi_a_current"] = compute_sqi_with_clip(x)
        out["sqi_a_band_noclip"] = band_power_ratio(x, f_low=0.5, f_high=8.0)
        out["sqi_a_adc_clip"] = out["sqi_a_current"]
        out["sqi_b_raw"] = band_power_ratio(x, f_low=0.5, f_high=8.0)
        out["sqi_c_qrs"] = band_power_ratio(x, f_low=5.0, f_high=15.0)
        out["sqi_c_ksqi"] = compute_ksqi(x)
        return out

    out["align_corr"] = alignment_correlation(filt_win, model_x)
    filt_prod = peak_normalize(filt_win)
    out["sqi_a_current"] = compute_sqi_with_clip(filt_prod)
    out["sqi_a_band_noclip"] = band_power_ratio(filt_win, f_low=0.5, f_high=8.0)
    out["sqi_a_adc_clip"] = compute_sqi_with_clip(filt_win)
    out["sqi_b_raw"] = band_power_ratio(raw_win, f_low=0.5, f_high=8.0)
    out["sqi_c_qrs"] = band_power_ratio(raw_win, f_low=5.0, f_high=15.0)
    out["sqi_c_ksqi"] = compute_ksqi(raw_win)
    return out


def build_window_frame(
    npz_path: Path,
    preds_path: Path,
    *,
    raw_dir: Path,
    nstdb_dir: Path,
    afdb_dir: Path,
    split_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    preds = pd.read_parquet(preds_path)
    with np.load(npz_path, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        record_ids = np.asarray(data["record_ids"], dtype=np.int64)
        window_starts = np.asarray(data["window_starts"], dtype=np.int64)
        fs = np.asarray(data["fs"], dtype=np.int32)
        noise_tracks = np.asarray(data["noise_tracks"]).astype(str)
        noise_starts = np.asarray(data["noise_starts"], dtype=np.int64)

    n = y.shape[0]
    if len(preds) != n:
        raise ValueError(f"{preds_path} has {len(preds)} rows; NPZ has {n}")
    if not np.array_equal(preds["y_true"].to_numpy(), y):
        raise ValueError(f"{preds_path} y_true not row-aligned with {npz_path}")
    if not np.array_equal(preds["record_id"].to_numpy(), record_ids):
        raise ValueError(f"{preds_path} record_id not row-aligned with {npz_path}")

    sos = design_bandpass_sos(
        fs=pp.FS_TARGET, order=pp.FILTER_ORDER, f_low=pp.F_LOW, f_high=pp.F_HIGH
    )
    cache: dict[tuple[str, str], RecordCache] = {}

    def get_cache(rid: int) -> RecordCache | None:
        info = decode_record(rid)
        key = (info.source, info.human_name)
        if key in cache:
            return cache[key]
        try:
            if info.source == "MIT-BIH":
                loaded = _load_mit(raw_dir, rid, sos)
            elif info.source == "NSTDB":
                loaded = _load_wfdb(nstdb_dir / info.human_name, sos, max_seconds=None)
            elif info.source == "AFDB":
                loaded = _load_wfdb(
                    afdb_dir / info.human_name, sos, max_seconds=AFDB_MAX_SECONDS
                )
            else:
                return None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load %s: %s", key, exc)
            return None
        cache[key] = loaded
        return loaded

    rows: list[dict[str, Any]] = []
    align_corrs: list[float] = []
    n_recon = 0
    n_mixture = 0
    n_fallback = 0

    for i in range(n):
        rid = int(record_ids[i])
        ws = int(window_starts[i])
        fs_i = int(fs[i])
        is_mixture = bool(noise_starts[i] >= 0 and noise_tracks[i] != "")
        raw_win = None
        filt_win = None
        if not is_mixture:
            rec = get_cache(rid)
            if rec is not None:
                sliced = _slice_window(rec, ws, fs_i)
                if sliced is not None:
                    raw_win, filt_win = sliced
                    n_recon += 1
                else:
                    n_fallback += 1
            else:
                n_fallback += 1
        else:
            n_mixture += 1

        scores = _scores_for_windows(
            raw_win, filt_win, X[i], is_mixture=is_mixture or raw_win is None
        )
        if np.isfinite(scores["align_corr"]):
            align_corrs.append(float(scores["align_corr"]))

        row = {
            "row_index": i,
            "record_id": rid,
            "patient_group": str(preds["patient_group"].iloc[i]),
            "window_start": ws,
            "fs": fs_i,
            "y_true": int(y[i]),
            "p_normal": float(preds["p_normal"].iloc[i]),
            "p_arr": float(preds["p_arr"].iloc[i]),
            "p_noise": float(preds["p_noise"].iloc[i]),
            "noise_track": noise_tracks[i],
            "noise_start": int(noise_starts[i]),
            "is_mixture": bool(is_mixture),
            "signal_source": scores["signal_source"],
            "align_corr": scores["align_corr"],
        }
        for col in VARIANT_COLS:
            row[col] = scores[col]
        if "fold" in preds.columns:
            row["fold"] = int(preds["fold"].iloc[i])
        rows.append(row)
        if (i + 1) % 5000 == 0:
            logger.info("%s: scored %d / %d windows", split_name, i + 1, n)

    frame = pd.DataFrame(rows)
    align_stats = {
        "split": split_name,
        "n_windows": n,
        "n_reconstructed": n_recon,
        "n_mixture": n_mixture,
        "n_fallback": n_fallback,
        "align_corr_n": len(align_corrs),
        "align_corr_median": float(np.median(align_corrs)) if align_corrs else float("nan"),
        "align_corr_mean": float(np.mean(align_corrs)) if align_corrs else float("nan"),
        "align_corr_min": float(np.min(align_corrs)) if align_corrs else float("nan"),
        "align_ok_median_ge_0_99": bool(
            align_corrs and float(np.median(align_corrs)) >= 0.99
        ),
        "records_cached": len(cache),
    }
    return frame, align_stats


def summarize_variants(
    frame: pd.DataFrame,
    *,
    tau_arr: float,
    tau_noise: float,
    split: str,
) -> pd.DataFrame:
    probs = frame[["p_normal", "p_arr", "p_noise"]].to_numpy(dtype=np.float64)
    y_pred = predict_with_thresholds(probs, tau=tau_arr, noise_threshold=tau_noise)
    y_true = frame["y_true"].to_numpy(dtype=np.int64)
    noise_to_arr = (y_true == 2) & (y_pred == 1)
    n_noise_to_arr = int(np.sum(noise_to_arr))

    rows: list[dict[str, Any]] = []
    for col in VARIANT_COLS:
        scores = frame[col].to_numpy(dtype=np.float64)
        finite = np.isfinite(scores)
        auc = noise_roc_auc(scores[finite], y_true[finite]) if finite.any() else float("nan")
        below = noise_to_arr & finite & (scores < SQI_THRESHOLD)
        # kSQI is not a 0–1 score; 0.45 threshold is reported but flagged.
        uses_045 = col != "sqi_c_ksqi"
        class_stats = {}
        for label, name in LABEL_NAMES.items():
            mask = (y_true == label) & finite
            vals = scores[mask]
            class_stats[name] = {
                "n": int(mask.sum()),
                "mean": float(np.mean(vals)) if vals.size else float("nan"),
                "std": float(np.std(vals)) if vals.size else float("nan"),
                "median": float(np.median(vals)) if vals.size else float("nan"),
                "p10": float(np.percentile(vals, 10)) if vals.size else float("nan"),
                "p90": float(np.percentile(vals, 90)) if vals.size else float("nan"),
            }
        rows.append(
            {
                "split": split,
                "variant": col,
                "roc_auc_noise_vs_rest": auc,
                "n_noise_to_arr": n_noise_to_arr,
                "n_noise_to_arr_below_0_45": int(np.sum(below)) if uses_045 else -1,
                "frac_noise_to_arr_below_0_45": (
                    float(np.mean(scores[noise_to_arr & finite] < SQI_THRESHOLD))
                    if uses_045 and np.any(noise_to_arr & finite)
                    else float("nan")
                ),
                "legacy_1088_reproduced": n_noise_to_arr == 1088,
                "threshold_0_45_applicable": uses_045,
                "mean_all": float(np.nanmean(scores)),
                "mean_normal": class_stats["Normal"]["mean"],
                "mean_arrhythmia": class_stats["Arrhythmia"]["mean"],
                "mean_noise": class_stats["Noise"]["mean"],
                "median_normal": class_stats["Normal"]["median"],
                "median_arrhythmia": class_stats["Arrhythmia"]["median"],
                "median_noise": class_stats["Noise"]["median"],
            }
        )
    return pd.DataFrame(rows)


def run_alert_ablation(
    frame: pd.DataFrame,
    *,
    split: str,
    k_values: tuple[int, ...] = (1, 2, 3),
    theta: float = 0.70,
) -> pd.DataFrame:
    """Offline streaming ablation on non-mixture records only."""
    stream = frame.loc[frame["noise_start"] < 0].copy()
    rows: list[dict[str, Any]] = []
    score_cols = {
        "none": None,
        "sqi_a_current": "sqi_a_current",
        "sqi_b_raw": "sqi_b_raw",
        "sqi_c_qrs": "sqi_c_qrs",
    }
    # Optional kSQI with Youden threshold supplied by caller via frame attrs.
    ksqi_thr = frame.attrs.get("ksqi_threshold")
    if ksqi_thr is not None:
        score_cols["sqi_c_ksqi"] = "sqi_c_ksqi"

    for barrier_name, col in score_cols.items():
        for k in k_values:
            false_alerts = 0
            total_alerts = 0
            critical = 0
            windows = 0
            for rid, group in stream.groupby("record_id", sort=False):
                g = group.sort_values("window_start", kind="mergesort")
                if col is None:
                    sqi = np.ones(len(g), dtype=np.float64)
                    barrier = False
                    sqi_min = SQI_THRESHOLD
                elif barrier_name == "sqi_c_ksqi":
                    # Gate when kSQI is *below* Youden threshold (low kurtosis → noise).
                    sqi = g[col].to_numpy(dtype=np.float64)
                    # Map to synthetic 0/1 vs sqi_min by comparing to Youden cut.
                    # classify_risk uses sqi < sqi_min → UNRELIABLE.
                    # Encode: pass score=1 if ksqi >= thr else 0, with sqi_min=0.5.
                    sqi = (sqi >= float(ksqi_thr)).astype(np.float64)
                    barrier = True
                    sqi_min = 0.5
                else:
                    sqi = g[col].to_numpy(dtype=np.float64)
                    barrier = True
                    sqi_min = SQI_THRESHOLD
                result = replay_false_noise_alerts(
                    g["window_start"].tolist(),
                    g["fs"].tolist(),
                    g["y_true"].tolist(),
                    g["p_arr"].tolist(),
                    sqi.tolist(),
                    k=k,
                    sqi_barrier=barrier,
                    sqi_min=sqi_min,
                    theta=theta,
                )
                false_alerts += result.false_noise_alerts
                total_alerts += result.total_alerts
                critical += result.critical_windows
                windows += result.windows
            rows.append(
                {
                    "split": split,
                    "barrier": barrier_name,
                    "k": k,
                    "theta": theta,
                    "false_noise_alerts": false_alerts,
                    "total_alerts": total_alerts,
                    "critical_windows": critical,
                    "stream_windows": windows,
                    "n_records": int(stream["record_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def plot_by_class(frame: pd.DataFrame, out_path: Path) -> None:
    variants = ["sqi_a_current", "sqi_b_raw", "sqi_c_qrs", "sqi_c_ksqi"]
    titles = {
        "sqi_a_current": "(a) post-filter 0.5–8 Hz",
        "sqi_b_raw": "(b) raw 0.5–8 Hz",
        "sqi_c_qrs": "(c) QRS 5–15 Hz",
        "sqi_c_ksqi": "(c) kSQI kurtosis",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for ax, col in zip(axes.ravel(), variants):
        data = [
            frame.loc[frame["y_true"] == lab, col].dropna().to_numpy()
            for lab in (0, 1, 2)
        ]
        ax.violinplot(data, showmeans=True, showmedians=True)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Normal", "Arrhythmia", "Noise"])
        ax.set_title(titles[col])
        ax.set_ylabel(col)
        if col != "sqi_c_ksqi":
            ax.axhline(SQI_THRESHOLD, color="0.4", linestyle="--", linewidth=0.8)
    fig.suptitle("SQI variants by class (FINAL_CONFIG test)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def decide_configuration(
    oof_summary: pd.DataFrame,
    oof_alerts: pd.DataFrame,
) -> dict[str, Any]:
    """Select SQI option from OOF only. Test is reported later, never used here."""
    baseline_false = int(
        oof_alerts.loc[
            (oof_alerts["barrier"] == "none") & (oof_alerts["k"] == 2),
            "false_noise_alerts",
        ].iloc[0]
    )
    a_false = int(
        oof_alerts.loc[
            (oof_alerts["barrier"] == "sqi_a_current") & (oof_alerts["k"] == 2),
            "false_noise_alerts",
        ].iloc[0]
    )
    candidates: list[dict[str, Any]] = []
    for variant, barrier in (
        ("sqi_b_raw", "sqi_b_raw"),
        ("sqi_c_qrs", "sqi_c_qrs"),
        ("sqi_c_ksqi", "sqi_c_ksqi"),
    ):
        sum_row = oof_summary.loc[oof_summary["variant"] == variant]
        if sum_row.empty:
            continue
        auc = float(sum_row["roc_auc_noise_vs_rest"].iloc[0])
        alert_rows = oof_alerts.loc[
            (oof_alerts["barrier"] == barrier) & (oof_alerts["k"] == 2)
        ]
        if alert_rows.empty:
            continue
        false_n = int(alert_rows["false_noise_alerts"].iloc[0])
        ok = (
            np.isfinite(auc)
            and auc >= 0.80
            and false_n < baseline_false
            and false_n < a_false
        )
        candidates.append(
            {
                "variant": variant,
                "barrier": barrier,
                "oof_auc": auc,
                "oof_false_noise_alerts_k2": false_n,
                "passes": ok,
            }
        )
    passed = [c for c in candidates if c["passes"]]
    if not passed:
        return {
            "adopt_new_option": False,
            "session4_sqi": "post_filter_legacy",
            "reason": (
                "No OOF candidate reached ROC-AUC>=0.80 AND fewer false Noise "
                f"alerts than barrier-off ({baseline_false}) and (a) ({a_false})."
            ),
            "baseline_false_noise_alerts_k2": baseline_false,
            "a_false_noise_alerts_k2": a_false,
            "candidates": candidates,
        }
    passed.sort(key=lambda c: (-c["oof_auc"], 0 if c["variant"] == "sqi_b_raw" else 1))
    best = passed[0]
    mode = {
        "sqi_b_raw": "pre_filter_band_0_5_8",
        "sqi_c_qrs": "pre_filter_qrs_5_15",
        "sqi_c_ksqi": "pre_filter_ksqi",
    }[best["variant"]]
    return {
        "adopt_new_option": True,
        "session4_sqi": mode,
        "chosen_variant": best["variant"],
        "reason": (
            f"OOF selected {best['variant']} (AUC={best['oof_auc']:.4f}, "
            f"false alerts K=2: {best['oof_false_noise_alerts_k2']} vs "
            f"none={baseline_false}, a={a_false})."
        ),
        "baseline_false_noise_alerts_k2": baseline_false,
        "a_false_noise_alerts_k2": a_false,
        "candidates": candidates,
    }


def _df_to_md(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = []
    for _, row in frame.iterrows():
        cells = []
        for col in cols:
            val = row[col]
            if isinstance(val, float):
                cells.append(f"{val:.6g}" if np.isfinite(val) else "nan")
            else:
                cells.append(str(val))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])


def write_conclusion(
    path: Path,
    *,
    decision: dict[str, Any],
    test_summary: pd.DataFrame,
    test_alerts: pd.DataFrame,
    alignment: dict[str, Any],
    n_noise_to_arr: int,
) -> None:
    summary_cols = [
        "variant",
        "roc_auc_noise_vs_rest",
        "n_noise_to_arr_below_0_45",
        "frac_noise_to_arr_below_0_45",
        "mean_noise",
        "mean_normal",
    ]
    lines = [
        "# SQI audit conclusion",
        "",
        "## What the code computes",
        "",
        "There is no literal «формула 2.2» string in the repo. The live function is",
        "`ai-dsp-service/app/dsp_pipeline.compute_sqi`: Welch power in 0.5–8 Hz over",
        "total power, returning 0 when `max|x| >= 5`. It is called **after** the",
        "0.5–8 Hz Butterworth in `ECGRingBuffer.get_window_result`, so on",
        "band-limited windows the ratio is near 1 (SOAP mean ≈ 0.98).",
        "",
        "## Alignment",
        "",
        f"- Test reconstructed windows: {alignment['test']['n_reconstructed']}",
        f"- Median corr(zscore(filt), X): {alignment['test']['align_corr_median']:.6f}",
        f"- Alignment OK (≥0.99): {alignment['test']['align_ok_median_ge_0_99']}",
        "",
        "## Noise→Arrhythmia vs legacy 1088",
        "",
        f"- FINAL_CONFIG test Noise→Arrhythmia count: **{n_noise_to_arr}**",
        f"- Legacy 1088 reproduced: **{n_noise_to_arr == 1088}**",
        "- Legacy figure used `dataset_test.npz` (n=32053) with 0.50/0.50 thresholds;",
        "  this audit uses split_v2 test (n=29078) with τ_arr=0.10 / τ_noise=0.70.",
        "",
        "## Test variant summary",
        "",
        _df_to_md(test_summary[summary_cols]),
        "",
        "## Streaming false Noise alerts (test, report only)",
        "",
        _df_to_md(test_alerts),
        "",
        "## Decision (OOF only)",
        "",
        f"- Adopt new option: **{decision['adopt_new_option']}**",
        f"- Session 4 SQI config: **{decision.get('session4_recommend', decision['session4_sqi'])}**",
        f"- Reason: {decision['reason']}",
        "",
    ]
    if not decision["adopt_new_option"] or decision.get("session4_recommend") == "post_filter_legacy":
        lines.extend(
            [
                "## Text fix required",
                "",
                "SQI does **not** work as a noise filter under the audited definitions.",
                "The thesis claim that 1088 Noise→Arrhythmia windows are cut by",
                "`SQI < 0.45` and `K = 2` must be **removed**.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Formula note",
                "",
                "See `formula.md` for the optional pre-filter SQI definition.",
                "Default runtime mode remains `post_filter` unless explicitly enabled.",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("results_new/sqi"))
    p.add_argument(
        "--train-npz",
        type=Path,
        default=Path("data/processed/dataset_train_split_v2.npz"),
    )
    p.add_argument(
        "--test-npz",
        type=Path,
        default=Path("data/processed/dataset_test_split_v2.npz"),
    )
    p.add_argument(
        "--oof-preds",
        type=Path,
        default=Path(
            "results_new/ablation/runs/no_attention/seed_42/oof_predictions.parquet"
        ),
    )
    p.add_argument(
        "--test-preds",
        type=Path,
        default=Path(
            "results_new/ablation/runs/no_attention/seed_42/test_predictions.parquet"
        ),
    )
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--nstdb-dir", type=Path, default=Path("data/external/nstdb"))
    p.add_argument("--afdb-dir", type=Path, default=Path("data/external/afdb"))
    p.add_argument("--tau-arr", type=float, default=0.10)
    p.add_argument("--tau-noise", type=float, default=0.70)
    p.add_argument("--theta", type=float, default=0.70)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Building OOF window SQI frame...")
    oof_frame, oof_align = build_window_frame(
        args.train_npz,
        args.oof_preds,
        raw_dir=args.raw_dir,
        nstdb_dir=args.nstdb_dir,
        afdb_dir=args.afdb_dir,
        split_name="oof",
    )
    logger.info("Building test window SQI frame...")
    test_frame, test_align = build_window_frame(
        args.test_npz,
        args.test_preds,
        raw_dir=args.raw_dir,
        nstdb_dir=args.nstdb_dir,
        afdb_dir=args.afdb_dir,
        split_name="test",
    )

    # kSQI Youden threshold from OOF only (Noise positive uses -ksqi? No:
    # higher kurtosis → cleaner ECG. Gate UNRELIABLE when kSQI < thr.
    oof_ksqi = oof_frame["sqi_c_ksqi"].to_numpy(dtype=np.float64)
    oof_noise = (oof_frame["y_true"].to_numpy() == 2).astype(np.int64)
    # youden_threshold on scores where higher ⇒ more Noise would invert;
    # use -ksqi so higher score = more Noise-like for roc_curve positive class.
    ksqi_thr = -youden_threshold(-oof_ksqi, oof_noise)
    oof_frame.attrs["ksqi_threshold"] = float(ksqi_thr)
    test_frame.attrs["ksqi_threshold"] = float(ksqi_thr)

    oof_path = out / "windows_oof.parquet"
    test_path = out / "windows_test.parquet"
    oof_frame.to_parquet(oof_path, index=False)
    test_frame.to_parquet(test_path, index=False)
    logger.info("Wrote %s and %s", oof_path, test_path)

    oof_summary = summarize_variants(
        oof_frame, tau_arr=args.tau_arr, tau_noise=args.tau_noise, split="oof"
    )
    test_summary = summarize_variants(
        test_frame, tau_arr=args.tau_arr, tau_noise=args.tau_noise, split="test"
    )
    summary = pd.concat([oof_summary, test_summary], ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)

    oof_alerts = run_alert_ablation(oof_frame, split="oof", theta=args.theta)
    test_alerts = run_alert_ablation(test_frame, split="test", theta=args.theta)
    alerts = pd.concat([oof_alerts, test_alerts], ignore_index=True)
    alerts.to_csv(out / "alerts.csv", index=False)

    plot_by_class(test_frame, out / "sqi_by_class.png")

    alignment = {"test": test_align, "oof": oof_align, "ksqi_youden_threshold_oof": ksqi_thr}
    (out / "alignment.json").write_text(
        json.dumps(alignment, indent=2), encoding="utf-8"
    )

    if not test_align["align_ok_median_ge_0_99"]:
        logger.warning(
            "Alignment median corr < 0.99 — raw SQI variants may be unreliable"
        )

    decision = decide_configuration(oof_summary, oof_alerts)
    # If alignment failed, do not trust pre-filter adoption.
    if not oof_align["align_ok_median_ge_0_99"] or not test_align["align_ok_median_ge_0_99"]:
        decision = {
            **decision,
            "adopt_new_option": False,
            "session4_sqi": "post_filter_legacy",
            "reason": (
                "Alignment median correlation < 0.99; pre-filter SQI not adopted. "
                + str(decision.get("reason", ""))
            ),
            "alignment_blocked": True,
        }

    # If OOF adopts but test does not confirm fewer alerts, keep option code-ready
    # but do not recommend for Session 4.
    if decision.get("adopt_new_option"):
        chosen = decision["chosen_variant"]
        barrier = {
            "sqi_b_raw": "sqi_b_raw",
            "sqi_c_qrs": "sqi_c_qrs",
            "sqi_c_ksqi": "sqi_c_ksqi",
        }[chosen]
        test_false = int(
            test_alerts.loc[
                (test_alerts["barrier"] == barrier) & (test_alerts["k"] == 2),
                "false_noise_alerts",
            ].iloc[0]
        )
        test_none = int(
            test_alerts.loc[
                (test_alerts["barrier"] == "none") & (test_alerts["k"] == 2),
                "false_noise_alerts",
            ].iloc[0]
        )
        test_a = int(
            test_alerts.loc[
                (test_alerts["barrier"] == "sqi_a_current") & (test_alerts["k"] == 2),
                "false_noise_alerts",
            ].iloc[0]
        )
        decision["test_false_noise_alerts_k2"] = test_false
        if not (test_false < test_none and test_false < test_a):
            decision["session4_recommend"] = "post_filter_legacy"
            decision["test_disagrees"] = True
            decision["reason"] += (
                f" Test did not confirm alert reduction (chosen={test_false}, "
                f"none={test_none}, a={test_a}); Session 4 keeps legacy."
            )
        else:
            decision["session4_recommend"] = decision["session4_sqi"]
            decision["test_disagrees"] = False
    else:
        decision["session4_recommend"] = "post_filter_legacy"
        decision["test_disagrees"] = False

    (out / "decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )

    n_noise_to_arr = int(test_summary["n_noise_to_arr"].iloc[0])
    write_conclusion(
        out / "conclusion.md",
        decision=decision,
        test_summary=test_summary,
        test_alerts=test_alerts,
        alignment=alignment,
        n_noise_to_arr=n_noise_to_arr,
    )
    logger.info("Decision: %s", decision["session4_recommend"])
    logger.info("Done. Artifacts in %s", out)


if __name__ == "__main__":
    main()
