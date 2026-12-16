from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import predict_with_thresholds

NAVY = "#1d4e78"
TEAL = "#269987"
TERRA = "#ba5b33"
RED = "#c53030"
SLATE = "#5c6f84"
ROC_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")
DPI = 300


def _comma(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}".replace(".", ",")


def _comma_formatter(decimals: int = 2) -> FuncFormatter:
    return FuncFormatter(lambda x, _pos: _comma(x, decimals))


def _comma_auto_formatter() -> FuncFormatter:
    def _fmt(x: float, _pos: int) -> str:
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        s = f"{x:.4g}"
        return s.replace(".", ",")

    return FuncFormatter(_fmt)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
            "font.size": 9.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#222222",
            "grid.linewidth": 0.6,
            "grid.color": "#cccccc",
            "grid.alpha": 0.45,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "svg.fonttype": "path",
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#222222")
    ax.grid(True, linestyle="-", linewidth=0.6, color="#cccccc", alpha=0.45)
    ax.set_axisbelow(True)


def _save_figure(
    fig: plt.Figure,
    stem: str,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in ("png", "svg"):
        target = out_dir / f"{stem}.{ext}"
        fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        written.append(target)
        for mdir in mirror_dirs:
            mdir.mkdir(parents=True, exist_ok=True)
            dest = mdir / f"{stem}.{ext}"
            shutil.copy2(target, dest)
            written.append(dest)
    plt.close(fig)
    return written


def _moving_average_3(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    for i in range(len(values)):
        lo = max(0, i - 1)
        hi = min(len(values), i + 2)
        out[i] = float(np.mean(values[lo:hi]))
    return out


def build_fig_oof_folds(
    report_json: Path,
    oof_parquet: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    report = json.loads(report_json.read_text(encoding="utf-8"))
    oof = report["oof"]
    chosen_epoch = int(report["chosen_epoch"])
    macro_ep = np.asarray(oof["macro_f1_per_epoch"], dtype=np.float64)
    sel_ep = np.asarray(oof["selection_per_epoch"], dtype=np.float64)
    smooth_ep = _moving_average_3(sel_ep)
    epochs = np.arange(1, len(macro_ep) + 1)

    df = pd.read_parquet(oof_parquet)
    probs = df[["p_normal", "p_arr", "p_noise"]].to_numpy(dtype=np.float64)
    y_true = df["y_true"].to_numpy(dtype=np.int64)
    y_pred = predict_with_thresholds(probs, tau=0.10, noise_threshold=0.70)
    folds = sorted(df["fold"].unique())

    fold_f1: list[float] = []
    fold_rec: list[np.ndarray] = []
    for f in folds:
        m = df["fold"].to_numpy() == f
        f1_val = float(f1_score(y_true[m], y_pred[m], average="macro", zero_division=0))
        _, rec, _, _ = precision_recall_fscore_support(
            y_true[m], y_pred[m], labels=[0, 1, 2], zero_division=0
        )
        fold_f1.append(f1_val)
        fold_rec.append(rec)
        print(
            f"fig_oof_folds panel b Fold {int(f)} (tau=0.10/0.70): "
            f"MacroF1={f1_val:.4f} | Normal={rec[0]:.4f} Arr={rec[1]:.4f} Noise={rec[2]:.4f}"
        )
    rec_mat = np.vstack(fold_rec)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.45, 2.85))
    _style_ax(ax1)
    _style_ax(ax2)

    ax1.plot(epochs, macro_ep, color=TEAL, linewidth=1.4, label="OOF Macro F1")
    ax1.plot(epochs, sel_ep, color=NAVY, linewidth=1.4, label="Оцінка відбору")
    ax1.plot(
        epochs,
        smooth_ep,
        color=TERRA,
        linewidth=1.2,
        linestyle="--",
        label="Згладжена (3 еп.)",
    )
    ax1.axvline(
        chosen_epoch,
        color="#444444",
        linestyle=":",
        linewidth=1.2,
        label=f"Обрана епоха {chosen_epoch}",
    )
    ax1.set_xlabel("Епоха")
    ax1.set_ylabel("Оцінка")
    ax1.set_xlim(1, len(epochs))
    ax1.xaxis.set_major_formatter(_comma_auto_formatter())
    ax1.yaxis.set_major_formatter(_comma_formatter(2))
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax1.text(0.02, 1.03, "а)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")

    x = np.arange(len(folds))
    w = 0.20
    series = [
        ("Macro F1", fold_f1, NAVY),
        ("Норма", rec_mat[:, 0], TEAL),
        ("Аритмія", rec_mat[:, 1], TERRA),
        ("Шум", rec_mat[:, 2], SLATE),
    ]
    for idx, (label, vals, color) in enumerate(series):
        offset = (idx - 1.5) * w
        ax2.bar(x + offset, vals, width=w, color=color, label=label, edgecolor="none")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Фолд {int(f)}" for f in folds])
    ax2.set_xlabel("Блок перехресної перевірки")
    ax2.set_ylabel("Значення метрики")
    ax2.set_ylim(0.0, 1.18)
    ax2.yaxis.set_major_formatter(_comma_formatter(1))
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)
    ax2.text(0.02, 1.03, "б)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")

    fig.tight_layout(w_pad=1.6)
    return _save_figure(fig, "fig_oof_folds", out_dir, mirror_dirs)


def build_fig_recipes_compare(
    table_csv: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    df = pd.read_csv(table_csv)
    df = df[df["config"] != "reference_old_final"].copy()
    label_map = {
        "baseline": "Базова\n(без EMA)",
        "+EMA": "+EMA\n(argmax)",
        "+EMA+thresholds_0.50_0.50": "+EMA\n(0,50/0,50)",
        "without_attention": "Без уваги\n(0,50/0,50)",
        "without_augmentation": "Без аугм.\n(0,50/0,50)",
        "final": "Фінальна\n(0,10/0,70)",
    }
    order = [
        "baseline",
        "+EMA",
        "+EMA+thresholds_0.50_0.50",
        "without_attention",
        "without_augmentation",
        "final",
    ]
    df["order"] = df["config"].map({k: i for i, k in enumerate(order)})
    df = df.sort_values("order").reset_index(drop=True)
    labels = [label_map[c] for c in df["config"]]
    x = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.45, 5.1))
    _style_ax(ax1)
    _style_ax(ax2)

    f1_mean = df["macro_f1_mean"].to_numpy(dtype=np.float64)
    f1_std = df["macro_f1_std"].to_numpy(dtype=np.float64)
    bars = ax1.bar(
        x,
        f1_mean,
        yerr=f1_std,
        width=0.55,
        color=NAVY,
        capsize=3.5,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
    )
    for bar, m, s in zip(bars, f1_mean, f1_std):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 0.005,
            _comma(m, 3),
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Macro F1 (5 seed)")
    ax1.set_ylim(0.75, 0.94)
    ax1.yaxis.set_major_formatter(_comma_formatter(2))
    ax1.text(0.01, 1.04, "а)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")

    w = 0.25
    rec_n = df["recall_normal_mean"].to_numpy(dtype=np.float64)
    rec_a = df["recall_arrhythmia_mean"].to_numpy(dtype=np.float64)
    rec_z = df["recall_noise_mean"].to_numpy(dtype=np.float64)
    b1 = ax2.bar(x - w, rec_n, width=w, color=NAVY, label="Норма")
    b2 = ax2.bar(x, rec_a, width=w, color=TERRA, label="Аритмія")
    b3 = ax2.bar(x + w, rec_z, width=w, color=TEAL, label="Шум")
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.008,
                _comma(h, 2),
                ha="center",
                va="bottom",
                fontsize=6.6,
                rotation=90,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Повнота (Recall)")
    ax2.set_ylim(0.70, 1.12)
    ax2.yaxis.set_major_formatter(_comma_formatter(2))
    ax2.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92, fontsize=7.8)
    ax2.text(0.01, 1.04, "б)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")

    fig.tight_layout(h_pad=1.6)
    return _save_figure(fig, "fig_recipes_compare", out_dir, mirror_dirs)


def build_fig_confusion_roc(
    roc_cm_json: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    payload = json.loads(roc_cm_json.read_text(encoding="utf-8"))
    cm = np.asarray(payload["cm"], dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    class_names = ["Норма", "Аритмія", "Шум"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.45, 2.85))
    im = ax1.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("#222222")
    ax1.set_xticks(range(3))
    ax1.set_yticks(range(3))
    ax1.set_xticklabels(class_names, fontsize=8.2)
    ax1.set_yticklabels(class_names, fontsize=8.2)
    ax1.set_xlabel("Передбачений клас")
    ax1.set_ylabel("Істинний клас")
    for i in range(3):
        for j in range(3):
            v = cm_norm[i, j]
            ax1.text(
                j,
                i,
                _comma(v, 3),
                ha="center",
                va="center",
                fontsize=8.2,
                color="white" if v > 0.55 else "#111111",
            )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.ax.yaxis.set_major_formatter(_comma_formatter(1))
    ax1.text(0.0, 1.04, "а)", transform=ax1.transAxes, fontsize=9.5, fontweight="bold")

    _style_ax(ax2)
    roc = payload["roc"]
    for idx, (key, label) in enumerate(
        (("normal", "Норма"), ("arrhythmia", "Аритмія"), ("noise", "Шум"))
    ):
        d = roc[key]
        ax2.plot(
            d["fpr"],
            d["tpr"],
            color=ROC_COLORS[idx],
            linewidth=1.4,
            label=f"{label} (AUC = {_comma(float(d['auc']), 3)})",
        )
    ax2.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="#222222",
        linestyle="--",
        linewidth=0.9,
        label="Випадковий класифікатор",
    )
    ax2.set_xlabel("Частка хибнопозитивних (FPR)")
    ax2.set_ylabel("Частка істиннопозитивних (TPR)")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    ax2.xaxis.set_major_formatter(_comma_formatter(1))
    ax2.yaxis.set_major_formatter(_comma_formatter(1))
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)
    ax2.text(0.0, 1.04, "б)", transform=ax2.transAxes, fontsize=9.5, fontweight="bold")

    fig.tight_layout(w_pad=1.6)
    return _save_figure(fig, "fig_confusion_roc", out_dir, mirror_dirs)


def build_fig_infer_time(
    latency_csv: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    df = pd.read_csv(latency_csv)
    pt = df.loc[df["backend"] == "pytorch"].iloc[0]
    ox = df.loc[df["backend"] == "onnx"].iloc[0]

    means = [float(pt["mean_ms"]), float(ox["mean_ms"])]
    stds = [float(pt["std_ms"]), float(ox["std_ms"])]
    p95s = [float(pt["p95_ms"]), float(ox["p95_ms"])]
    speedup = means[0] / means[1]

    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    _style_ax(ax)

    x = np.array([0, 1])
    bars = ax.bar(
        x,
        means,
        yerr=stds,
        width=0.45,
        color=[NAVY, TEAL],
        capsize=4.5,
        error_kw={"elinewidth": 1.2, "ecolor": "#111111"},
    )
    ax.axhline(25.0, color=RED, linestyle="--", linewidth=1.2, label="Бюджет 25 мс")

    for idx, (bar, m, s, p95) in enumerate(zip(bars, means, stds, p95s)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 0.65,
            f"{_comma(m, 2)} ± {_comma(s, 2)} мс\n(p95: {_comma(p95, 2)} мс)",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    ax.text(
        0.97,
        0.78,
        f"Прискорення ONNX: ×{_comma(speedup, 2)}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0"},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["PyTorch (CPU)", "ONNX Runtime (CPU)"])
    ax.set_ylabel("Затримка інференсу (мс)")
    ax.set_ylim(0.0, 27.5)
    ax.yaxis.set_major_formatter(_comma_auto_formatter())
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    return _save_figure(fig, "fig_infer_time", out_dir, mirror_dirs)


def build_fig_rss_memory(
    rss_csv: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    df = pd.read_csv(rss_csv)
    t = df["t_s"].to_numpy(dtype=np.float64)
    rss_mib = df["rss_bytes"].to_numpy(dtype=np.float64) / (1024.0 * 1024.0)
    rmin = float(np.min(rss_mib))
    rmax = float(np.max(rss_mib))
    delta = rmax - rmin

    fig, ax = plt.subplots(figsize=(6.2, 2.85))
    _style_ax(ax)

    ax.plot(t, rss_mib, color=NAVY, linewidth=1.3, label="RSS процесу")
    ax.axhline(rmin, color=TEAL, linestyle="--", linewidth=0.9, label=f"Мін.: {_comma(rmin, 2)} МіБ")
    ax.axhline(rmax, color=TERRA, linestyle="--", linewidth=0.9, label=f"Макс.: {_comma(rmax, 2)} МіБ (Δ = {_comma(delta, 2)} МіБ)")

    pad = max(0.35, delta * 1.5)
    ax.set_ylim(rmin - pad, rmax + pad)
    ax.set_xlim(0.0, float(np.max(t)))
    ax.set_xlabel("Час (с)")
    ax.set_ylabel("Резидентна пам’ять RSS (МіБ)")
    ax.xaxis.set_major_formatter(_comma_auto_formatter())
    ax.yaxis.set_major_formatter(_comma_formatter(2))
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    return _save_figure(fig, "fig_rss_memory", out_dir, mirror_dirs)


def build_fig_queue_backpressure(
    bp_csv: Path,
    bp_json: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    df = pd.read_csv(bp_csv)
    meta = json.loads(bp_json.read_text(encoding="utf-8"))
    t = df["t_s"].dropna().to_numpy(dtype=np.float64)
    q = df["queue_depth"].dropna().to_numpy(dtype=np.float64)
    d = df["dropped_cum"].dropna().to_numpy(dtype=np.float64)
    lats = df["latency_ms"].dropna().to_numpy(dtype=np.float64)
    t_lat = np.linspace(0.0, float(meta["duration_s_requested"]), num=len(lats))
    maxsize = int(meta["maxsize"])

    fig, axes = plt.subplots(3, 1, figsize=(6.2, 4.9), sharex=True)
    for ax in axes:
        _style_ax(ax)

    axes[0].plot(t, q, color=NAVY, linewidth=1.15)
    axes[0].axhline(maxsize, color=RED, linestyle="--", linewidth=1.0, label=f"Q_max = {maxsize}")
    axes[0].set_ylabel("Глибина черги")
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)
    axes[0].yaxis.set_major_formatter(_comma_auto_formatter())

    axes[1].plot(t, d, color=TERRA, linewidth=1.15)
    axes[1].set_ylabel("Відкинуті кадри\n(накопичено)")
    axes[1].yaxis.set_major_formatter(_comma_auto_formatter())

    axes[2].plot(t_lat, lats, color=TEAL, linewidth=0.95)
    axes[2].set_ylabel("Затримка в черзі (мс)")
    axes[2].set_xlabel("Час (с)")
    axes[2].xaxis.set_major_formatter(_comma_auto_formatter())
    axes[2].yaxis.set_major_formatter(_comma_auto_formatter())

    fig.tight_layout(h_pad=0.7)
    return _save_figure(fig, "fig_queue_backpressure", out_dir, mirror_dirs)


def build_fig_k6_latency(
    k6_csv: Path,
    out_dir: Path,
    mirror_dirs: Iterable[Path],
) -> list[Path]:
    df = pd.read_csv(k6_csv)

    def _pick(scenario: str, endpoint: str) -> tuple[float, float]:
        sub = df[(df["scenario"] == scenario) & (df["endpoint"] == endpoint)]
        row = sub.iloc[0]
        return float(row["med_ms"]), float(row["p95_ms"])

    items = [
        ("smoke\n(список)", *_pick("smoke", "patients_list")),
        ("doctor_api\n(список)", *_pick("doctor_api", "patients_list")),
        ("doctor_api\n(картка)", *_pick("doctor_api", "patient_detail")),
        ("doctor_api\n(тривоги)", *_pick("doctor_api", "patient_alerts")),
        ("STOMP\n(з’єднання)", *_pick("live_monitoring", "stomp_connect_ms")),
        ("STOMP\n(1-й кадр)", *_pick("live_monitoring", "stomp_first_telemetry_ms")),
        ("auth_login\n(JWT)", *_pick("auth_login", "auth_login")),
    ]

    labels = [it[0] for it in items]
    p50 = np.array([it[1] for it in items], dtype=np.float64)
    p95 = np.array([it[2] for it in items], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.45, 3.2))
    _style_ax(ax)

    x = np.arange(len(items))
    w = 0.36
    b1 = ax.bar(x - w / 2.0, p50, width=w, color=NAVY, label="Медіана (P50)")
    b2 = ax.bar(x + w / 2.0, p95, width=w, color=TEAL, label="95-й перцентиль (P95)")

    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            dec = 1 if h >= 10.0 else 2
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + max(p95) * 0.015,
                _comma(h, dec),
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Затримка (мс)")
    ax.set_ylim(0.0, float(np.max(p95)) * 1.18)
    ax.yaxis.set_major_formatter(_comma_auto_formatter())
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    return _save_figure(fig, "fig_k6_latency", out_dir, mirror_dirs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results_new" / "figures_out")
    parser.add_argument(
        "--mirror-dirs",
        type=Path,
        nargs="*",
        default=[
            ROOT / "results_new" / "figures" / "ua",
            ROOT / "private" / "review-2026-12" / "results_new" / "figures",
        ],
    )
    parser.add_argument(
        "--oof-report",
        type=Path,
        default=ROOT / "private" / "review-2026-12" / "results_new" / "ablation" / "runs" / "no_attention" / "seed_42" / "report.json",
    )
    parser.add_argument(
        "--oof-parquet",
        type=Path,
        default=ROOT / "private" / "review-2026-12" / "results_new" / "ablation" / "runs" / "no_attention" / "seed_42" / "oof_predictions.parquet",
    )
    parser.add_argument(
        "--ablation-table",
        type=Path,
        default=ROOT / "results_new" / "ablation" / "table_3_2_new.csv",
    )
    parser.add_argument(
        "--roc-cm-json",
        type=Path,
        default=ROOT / "results_new" / "deployed_roc_cm.json",
    )
    parser.add_argument(
        "--latency-csv",
        type=Path,
        default=ROOT / "results_new" / "perf" / "latency_summary.csv",
    )
    parser.add_argument(
        "--rss-csv",
        type=Path,
        default=ROOT / "results_new" / "perf" / "rss_over_time.csv",
    )
    parser.add_argument(
        "--bp-csv",
        type=Path,
        default=ROOT / "results_new" / "perf" / "backpressure_60_20.csv",
    )
    parser.add_argument(
        "--bp-json",
        type=Path,
        default=ROOT / "results_new" / "perf" / "backpressure_60_20.json",
    )
    parser.add_argument(
        "--k6-csv",
        type=Path,
        default=ROOT / "results_new" / "perf" / "k6_latency_by_endpoint.csv",
    )
    args = parser.parse_args()

    _apply_style()
    written: list[Path] = []
    written.extend(build_fig_oof_folds(args.oof_report, args.oof_parquet, args.out_dir, args.mirror_dirs))
    written.extend(build_fig_recipes_compare(args.ablation_table, args.out_dir, args.mirror_dirs))
    written.extend(build_fig_confusion_roc(args.roc_cm_json, args.out_dir, args.mirror_dirs))
    written.extend(build_fig_infer_time(args.latency_csv, args.out_dir, args.mirror_dirs))
    written.extend(build_fig_rss_memory(args.rss_csv, args.out_dir, args.mirror_dirs))
    written.extend(build_fig_queue_backpressure(args.bp_csv, args.bp_json, args.out_dir, args.mirror_dirs))
    written.extend(build_fig_k6_latency(args.k6_csv, args.out_dir, args.mirror_dirs))

    print(f"Generated {len(written)} figure files into {args.out_dir} and mirrors:")
    for p in sorted(set(written)):
        if p.parent == args.out_dir:
            print(f"  {p}")


if __name__ == "__main__":
    main()
