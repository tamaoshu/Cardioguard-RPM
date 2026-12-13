"""Offline risk-automaton replay and alarm metrics.

Replays AlertService logic on saved per-window probabilities. Does not run
inference. Operating-point selection uses OOF ``source=all`` only, after
``docs/evaluation/alarm_selection_rule.md`` (fixed before test) exists.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_split import decode_record
from preprocess_data import STEP_SEC, WINDOW_SEC
from sqi_analysis import expected_step_orig
from train import predict_with_thresholds

logger = logging.getLogger(__name__)

RiskStatus = Literal["UNRELIABLE", "NORMAL", "PRE_ALERT", "CRITICAL"]

LABEL_ARR: int = 1
LABEL_NOISE: int = 2
PRE_ALERT_FLOOR: float = 0.35
SQI_MIN: float = 0.45
TAU_ARR_FINAL: float = 0.10
TAU_NOISE_FINAL: float = 0.70

THETA_GRID: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8)
K_GRID: tuple[int, ...] = (1, 2, 3)
SQI_MODES: tuple[str, ...] = ("none", "pre_filter_ksqi")
REPORT_SOURCES: tuple[str, ...] = ("all", "AFDB", "MIT-BIH")

DEFAULT_OUT = Path("results_new/alarms")
DEFAULT_SELECTION_RULE = Path("docs/evaluation/alarm_selection_rule.md")
DEFAULT_KSQI_ALIGNMENT = Path("results_new/sqi/alignment.json")


def structural_min_latency_sec(k: int, *, window_sec: float = WINDOW_SEC, step_sec: float = STEP_SEC) -> float:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return float(window_sec + (k - 1) * step_sec)


def record_source(record_id: int) -> str:
    return decode_record(int(record_id)).source


def mapped_ksqi_score(ksqi: float, *, threshold: float) -> float:
    """Map kurtosis to Java-compatible {0, 1} quality."""
    if not np.isfinite(ksqi):
        return 0.0
    return 1.0 if float(ksqi) >= float(threshold) else 0.0


def classify_risk_session4(
    p_arrhythmia: float,
    *,
    predicted_noise: bool,
    sqi: float,
    sqi_barrier: bool,
    theta: float,
    pre_alert_floor: float = PRE_ALERT_FLOOR,
    sqi_min: float = SQI_MIN,
) -> RiskStatus:
    """Mirror AlertService after Session-4 priority / Noise veto fix."""
    if sqi_barrier and float(sqi) < float(sqi_min):
        return "UNRELIABLE"
    if predicted_noise:
        return "NORMAL" if float(p_arrhythmia) < float(pre_alert_floor) else "PRE_ALERT"
    if float(p_arrhythmia) < float(pre_alert_floor):
        return "NORMAL"
    if float(p_arrhythmia) < float(theta):
        return "PRE_ALERT"
    return "CRITICAL"


def predicted_noise_mask(
    p_normal: np.ndarray,
    p_arr: np.ndarray,
    p_noise: np.ndarray,
    *,
    tau_arr: float = TAU_ARR_FINAL,
    tau_noise: float = TAU_NOISE_FINAL,
) -> np.ndarray:
    probs = np.column_stack(
        [
            np.asarray(p_normal, dtype=np.float64),
            np.asarray(p_arr, dtype=np.float64),
            np.asarray(p_noise, dtype=np.float64),
        ]
    )
    preds = predict_with_thresholds(probs, tau=tau_arr, noise_threshold=tau_noise)
    return preds == LABEL_NOISE


@dataclass(frozen=True)
class Episode:
    record_id: int
    start_idx: int  # inclusive index into sorted record arrays
    end_idx: int  # inclusive
    t0_sec: float


@dataclass(frozen=True)
class AlertEvent:
    record_id: int
    trigger_pos: int  # index into sorted record arrays
    t_alert_sec: float
    in_episode: bool


@dataclass(frozen=True)
class ReplayBundle:
    alerts: list[AlertEvent]
    episodes: list[Episode]
    n_windows: int
    detection_latency_sec: list[float]


def _episodes_for_record(
    record_id: int,
    y_true: Sequence[int],
    window_starts: Sequence[int],
    fs_values: Sequence[int],
) -> list[Episode]:
    episodes: list[Episode] = []
    n = len(y_true)
    i = 0
    while i < n:
        if int(y_true[i]) != LABEL_ARR:
            i += 1
            continue
        j = i
        while j + 1 < n and int(y_true[j + 1]) == LABEL_ARR:
            # Episode is maximal consecutive Arrhythmia labels in sorted order;
            # hop gaps still split clinically contiguous time but keep the
            # label-series definition required by the protocol.
            next_ok = int(window_starts[j + 1]) == int(window_starts[j]) + expected_step_orig(
                int(fs_values[j])
            ) and int(fs_values[j + 1]) == int(fs_values[j])
            if not next_ok:
                break
            j += 1
        fs0 = max(int(fs_values[i]), 1)
        t0 = float(window_starts[i]) / float(fs0)
        episodes.append(Episode(record_id, i, j, t0))
        i = j + 1
    return episodes


def replay_record(
    record_id: int,
    window_starts: Sequence[int],
    fs_values: Sequence[int],
    y_true: Sequence[int],
    p_arr: Sequence[float],
    predicted_noise: Sequence[bool],
    sqi: Sequence[float],
    *,
    k: int,
    theta: float,
    sqi_barrier: bool,
    pre_alert_floor: float = PRE_ALERT_FLOOR,
    sqi_min: float = SQI_MIN,
    window_sec: float = WINDOW_SEC,
) -> ReplayBundle:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    n = len(window_starts)
    if not (
        n
        == len(fs_values)
        == len(y_true)
        == len(p_arr)
        == len(predicted_noise)
        == len(sqi)
    ):
        raise ValueError("All stream arrays must have equal length")

    order = np.argsort(np.asarray(window_starts, dtype=np.int64), kind="mergesort")
    starts = [int(window_starts[i]) for i in order]
    fs_ord = [int(fs_values[i]) for i in order]
    y_ord = [int(y_true[i]) for i in order]
    p_ord = [float(p_arr[i]) for i in order]
    noise_ord = [bool(predicted_noise[i]) for i in order]
    sqi_ord = [float(sqi[i]) for i in order]

    episodes = _episodes_for_record(record_id, y_ord, starts, fs_ord)
    episode_membership = np.full(n, -1, dtype=np.int64)
    for ep_i, ep in enumerate(episodes):
        episode_membership[ep.start_idx : ep.end_idx + 1] = ep_i

    alerts: list[AlertEvent] = []
    streak = 0
    prev_start: int | None = None
    prev_fs: int | None = None

    for pos in range(n):
        start = starts[pos]
        fs = fs_ord[pos]
        if prev_start is not None and prev_fs is not None:
            if fs != prev_fs or start != prev_start + expected_step_orig(fs):
                streak = 0
        risk = classify_risk_session4(
            p_ord[pos],
            predicted_noise=noise_ord[pos],
            sqi=sqi_ord[pos],
            sqi_barrier=sqi_barrier,
            theta=theta,
            pre_alert_floor=pre_alert_floor,
            sqi_min=sqi_min,
        )
        if risk == "CRITICAL":
            streak += 1
            if streak >= k:
                t_alert = float(start) / float(max(fs, 1)) + float(window_sec)
                in_ep = int(episode_membership[pos]) >= 0
                alerts.append(
                    AlertEvent(record_id, pos, t_alert, in_ep)
                )
                streak = 0
        else:
            streak = 0
        prev_start = start
        prev_fs = fs

    # Detection latency: first alert whose trigger window lies inside episode.
    latencies: list[float] = []
    for ep in episodes:
        first = None
        for alert in alerts:
            if ep.start_idx <= alert.trigger_pos <= ep.end_idx:
                first = alert
                break
        if first is not None:
            latencies.append(float(first.t_alert_sec - ep.t0_sec))

    return ReplayBundle(
        alerts=alerts,
        episodes=episodes,
        n_windows=n,
        detection_latency_sec=latencies,
    )


def summarize_replay(
    bundles: Sequence[ReplayBundle],
    *,
    k: int,
    step_sec: float = STEP_SEC,
) -> dict[str, float | int]:
    n_windows = int(sum(b.n_windows for b in bundles))
    episodes = [ep for b in bundles for ep in b.episodes]
    alerts = [a for b in bundles for a in b.alerts]
    latencies = [lat for b in bundles for lat in b.detection_latency_sec]

    n_episodes = len(episodes)
    n_alerts = len(alerts)
    n_true_alerts = sum(1 for a in alerts if a.in_episode)
    n_false_alerts = n_alerts - n_true_alerts

    detected = 0
    for b in bundles:
        for ep in b.episodes:
            if any(ep.start_idx <= a.trigger_pos <= ep.end_idx for a in b.alerts):
                detected += 1

    hours = (n_windows * float(step_sec)) / 3600.0 if n_windows else float("nan")
    sens = float(detected / n_episodes) if n_episodes else float("nan")
    fa_per_hour = float(n_false_alerts / hours) if hours and hours > 0 else float("nan")
    ppv = float(n_true_alerts / n_alerts) if n_alerts else float("nan")
    alerts_per_ep = float(n_true_alerts / n_episodes) if n_episodes else float("nan")

    if latencies:
        med = float(np.median(latencies))
        p90 = float(np.percentile(latencies, 90))
    else:
        med = float("nan")
        p90 = float("nan")

    return {
        "n_windows": n_windows,
        "n_episodes": n_episodes,
        "n_episodes_detected": detected,
        "episode_sensitivity": sens,
        "n_alerts": n_alerts,
        "n_true_alerts": n_true_alerts,
        "n_false_alerts": n_false_alerts,
        "false_alerts_per_hour": fa_per_hour,
        "ppv": ppv,
        "alerts_per_episode": alerts_per_ep,
        "latency_median_sec": med,
        "latency_p90_sec": p90,
        "structural_min_latency_sec": structural_min_latency_sec(k, step_sec=step_sec),
        "hours": float(hours) if n_windows else float("nan"),
    }


def load_ksqi_threshold(alignment_path: Path) -> float:
    data = json.loads(alignment_path.read_text(encoding="utf-8"))
    return float(data["ksqi_youden_threshold_oof"])


def verify_alignment(windows: pd.DataFrame, preds: pd.DataFrame, *, label: str) -> None:
    if len(windows) != len(preds):
        raise ValueError(f"{label}: windows {len(windows)} != preds {len(preds)}")
    if not np.array_equal(
        windows["y_true"].to_numpy(), preds["y_true"].to_numpy()
    ):
        raise ValueError(f"{label}: y_true mismatch vs predictions parquet")
    if not np.array_equal(
        windows["record_id"].to_numpy(), preds["record_id"].to_numpy()
    ):
        raise ValueError(f"{label}: record_id mismatch vs predictions parquet")


def prepare_frame(windows: pd.DataFrame, *, ksqi_threshold: float) -> pd.DataFrame:
    frame = windows.copy()
    frame["source"] = [record_source(int(r)) for r in frame["record_id"]]
    noise = predicted_noise_mask(
        frame["p_normal"].to_numpy(),
        frame["p_arr"].to_numpy(),
        frame["p_noise"].to_numpy(),
    )
    frame["predicted_noise"] = noise
    frame["sqi_mapped"] = [
        mapped_ksqi_score(float(v), threshold=ksqi_threshold)
        for v in frame["sqi_c_ksqi"].to_numpy(dtype=np.float64)
    ]
    return frame


def filter_source(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    if source == "all":
        return frame
    if source not in {"AFDB", "MIT-BIH"}:
        raise ValueError(f"Unsupported source filter: {source}")
    return frame.loc[frame["source"] == source].copy()


def evaluate_grid_on_frame(
    frame: pd.DataFrame,
    *,
    split: str,
    source: str,
    thetas: Sequence[float] = THETA_GRID,
    ks: Sequence[int] = K_GRID,
    sqi_modes: Sequence[str] = SQI_MODES,
) -> pd.DataFrame:
    subset = filter_source(frame, source)
    rows: list[dict[str, object]] = []
    for theta in thetas:
        for k in ks:
            for sqi_mode in sqi_modes:
                sqi_barrier = sqi_mode == "pre_filter_ksqi"
                bundles: list[ReplayBundle] = []
                for rid, group in subset.groupby("record_id", sort=False):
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
                stats = summarize_replay(bundles, k=int(k))
                rows.append(
                    {
                        "split": split,
                        "source": source,
                        "theta": float(theta),
                        "k": int(k),
                        "sqi_mode": sqi_mode,
                        **stats,
                    }
                )
    return pd.DataFrame(rows)


def select_operating_point(oof_all: pd.DataFrame) -> dict[str, object]:
    """Apply selection_rule.md on OOF source=all rows."""
    grid = oof_all.loc[
        (oof_all["split"] == "oof") & (oof_all["source"] == "all")
    ].copy()
    if grid.empty:
        raise ValueError("No OOF/all rows for operating-point selection")

    candidates = grid.loc[grid["episode_sensitivity"] >= 0.90].copy()
    if candidates.empty:
        # Diagnostic only — rule is not relaxed.
        ranked = grid.sort_values(
            by=["episode_sensitivity", "false_alerts_per_hour", "k", "theta"],
            ascending=[False, True, True, False],
            kind="mergesort",
        )
        best = ranked.iloc[0]
        return {
            "selected": False,
            "constraint_met": False,
            "reason": "No OOF/all point reached episode sensitivity >= 0.90",
            "diagnostic_theta": float(best["theta"]),
            "diagnostic_k": int(best["k"]),
            "diagnostic_sqi_mode": str(best["sqi_mode"]),
            "diagnostic_episode_sensitivity": float(best["episode_sensitivity"]),
            "diagnostic_false_alerts_per_hour": float(best["false_alerts_per_hour"]),
        }

    # Sort: min FA/hour, then smaller K, then larger theta; among remaining
    # ties prefer pre_filter_ksqi over none (rule steps 2–5).
    candidates = candidates.copy()
    candidates["_sqi_rank"] = candidates["sqi_mode"].map(
        {"pre_filter_ksqi": 0, "none": 1}
    ).fillna(2)
    ranked = candidates.sort_values(
        by=["false_alerts_per_hour", "k", "theta", "_sqi_rank"],
        ascending=[True, True, False, True],
        kind="mergesort",
    )
    chosen = ranked.iloc[0]

    return {
        "selected": True,
        "constraint_met": True,
        "theta": float(chosen["theta"]),
        "k": int(chosen["k"]),
        "sqi_mode": str(chosen["sqi_mode"]),
        "oof_episode_sensitivity": float(chosen["episode_sensitivity"]),
        "oof_false_alerts_per_hour": float(chosen["false_alerts_per_hour"]),
        "oof_ppv": float(chosen["ppv"]),
        "oof_latency_median_sec": float(chosen["latency_median_sec"]),
        "oof_latency_p90_sec": float(chosen["latency_p90_sec"]),
        "selection_split": "oof",
        "selection_source": "all",
        "rule_file": str(DEFAULT_SELECTION_RULE),
    }


def latency_rows_for_point(
    frame: pd.DataFrame,
    *,
    split: str,
    theta: float,
    k: int,
    sqi_mode: str,
) -> pd.DataFrame:
    subset = filter_source(frame, "all")
    sqi_barrier = sqi_mode == "pre_filter_ksqi"
    rows: list[dict[str, object]] = []
    ep_id = 0
    for rid, group in subset.groupby("record_id", sort=False):
        g = group.sort_values("window_start", kind="mergesort")
        sqi_vals = (
            g["sqi_mapped"].to_numpy(dtype=np.float64)
            if sqi_barrier
            else np.ones(len(g), dtype=np.float64)
        )
        bundle = replay_record(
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
        for ep in bundle.episodes:
            first = next(
                (
                    a
                    for a in bundle.alerts
                    if ep.start_idx <= a.trigger_pos <= ep.end_idx
                ),
                None,
            )
            latency = float(first.t_alert_sec - ep.t0_sec) if first else float("nan")
            rows.append(
                {
                    "split": split,
                    "source": "all",
                    "record_id": int(rid),
                    "episode_id": ep_id,
                    "episode_t0_sec": ep.t0_sec,
                    "detected": first is not None,
                    "latency_sec": latency,
                    "theta": float(theta),
                    "k": int(k),
                    "sqi_mode": sqi_mode,
                }
            )
            ep_id += 1
    return pd.DataFrame(rows)


def plot_sens_vs_fa(metrics: pd.DataFrame, operating: dict[str, object], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    oof = metrics.loc[(metrics["split"] == "oof") & (metrics["source"] == "all")]
    for sqi_mode, marker in (("none", "o"), ("pre_filter_ksqi", "s")):
        sub = oof.loc[oof["sqi_mode"] == sqi_mode]
        ax.scatter(
            sub["false_alerts_per_hour"],
            sub["episode_sensitivity"],
            marker=marker,
            label=sqi_mode,
            alpha=0.85,
        )
    if operating.get("selected"):
        ax.scatter(
            [operating["oof_false_alerts_per_hour"]],
            [operating["oof_episode_sensitivity"]],
            marker="*",
            s=220,
            c="black",
            label="OOF selected",
            zorder=5,
        )
    ax.axhline(0.90, color="gray", linestyle="--", linewidth=1, label="sens ≥ 0.90")
    ax.set_xlabel("False alerts / hour (replayed record time)")
    ax.set_ylabel("Episode sensitivity")
    ax.set_title("OOF alarm grid (source=all)")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_latency_hist(latency: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for split, color in (("oof", "#1f77b4"), ("test", "#ff7f0e")):
        vals = latency.loc[
            (latency["split"] == split) & latency["detected"], "latency_sec"
        ].dropna()
        if len(vals) == 0:
            continue
        ax.hist(vals, bins=20, alpha=0.5, label=f"{split} (n={len(vals)})", color=color)
    ax.set_xlabel("Detection latency (s)")
    ax.set_ylabel("Episodes")
    ax.set_title("Latency at selected operating point (source=all)")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_readme(
    path: Path,
    *,
    operating: dict[str, object],
    metrics: pd.DataFrame,
) -> None:
    def row(split: str, source: str) -> pd.Series | None:
        if not operating.get("selected"):
            return None
        hit = metrics.loc[
            (metrics["split"] == split)
            & (metrics["source"] == source)
            & (metrics["theta"] == operating["theta"])
            & (metrics["k"] == operating["k"])
            & (metrics["sqi_mode"] == operating["sqi_mode"])
        ]
        return hit.iloc[0] if len(hit) else None

    lines = [
        "# Чесні метрики тривог (Сесія 4)",
        "",
        "Офлайн-повтор автомата ризику на збережених ймовірностях FINAL_CONFIG",
        "(seed 42, `no_attention`). Нового інференсу немає. Крок вікна в коді —",
        "**2 с** (`preprocess_data.STEP_SEC`).",
        "",
    ]
    if operating.get("selected"):
        lines.extend(
            [
                "## Робоча точка (обрана лише на OOF, source=all)",
                "",
                f"- θ_pat = `{operating['theta']}`, K = `{operating['k']}`, "
                f"SQI = `{operating['sqi_mode']}`",
                f"- OOF: чутливість епізодів = `{operating['oof_episode_sensitivity']:.4f}`, "
                f"хибні/год = `{operating['oof_false_alerts_per_hour']:.4f}`, "
                f"PPV = `{operating['oof_ppv']:.4f}`, "
                f"затримка median/p90 = `{operating['oof_latency_median_sec']:.2f}` / "
                f"`{operating['oof_latency_p90_sec']:.2f}` с",
                "",
            ]
        )
        test_all = row("test", "all")
        if test_all is not None:
            lines.extend(
                [
                    "### Тест (source=all) — лише звіт",
                    "",
                    f"- чутливість = `{float(test_all['episode_sensitivity']):.4f}`",
                    f"- хибні/год = `{float(test_all['false_alerts_per_hour']):.4f}`",
                    f"- PPV = `{float(test_all['ppv']):.4f}`",
                    f"- затримка median/p90 = `{float(test_all['latency_median_sec']):.2f}` / "
                    f"`{float(test_all['latency_p90_sec']):.2f}` с",
                    "",
                ]
            )
        for split in ("oof", "test"):
            afdb = row(split, "AFDB")
            if afdb is None:
                continue
            lines.extend(
                [
                    f"### AFDB ({split}) — епізоди фібриляції",
                    "",
                    f"- чутливість = `{float(afdb['episode_sensitivity']):.4f}`",
                    f"- хибні/год = `{float(afdb['false_alerts_per_hour']):.4f}`",
                    f"- затримка median/p90 = `{float(afdb['latency_median_sec']):.2f}` / "
                    f"`{float(afdb['latency_p90_sec']):.2f}` с",
                    "",
                ]
            )
    else:
        th = operating.get("diagnostic_theta")
        kk = operating.get("diagnostic_k")
        sm = operating.get("diagnostic_sqi_mode")
        lines.extend(
            [
                "## Робоча точка не обрана",
                "",
                "Обмеження чутливості ≥ 0.90 на OOF/all не виконане; правило не",
                "послаблювалось. Діагностична точка (макс. OOF чутливість → мін.",
                f"FA/год → менше K): θ=`{th}`, K=`{kk}`, SQI=`{sm}`, "
                f"OOF sens=`{operating.get('diagnostic_episode_sensitivity')}`, "
                f"OOF FA/год=`{operating.get('diagnostic_false_alerts_per_hour')}`.",
                "",
            ]
        )
        # Report diagnostic metrics for transparency (not a selected point).
        for split in ("oof", "test"):
            for source in ("all", "AFDB"):
                hit = metrics.loc[
                    (metrics["split"] == split)
                    & (metrics["source"] == source)
                    & (metrics["theta"] == th)
                    & (metrics["k"] == kk)
                    & (metrics["sqi_mode"] == sm)
                ]
                if hit.empty:
                    continue
                x = hit.iloc[0]
                title = (
                    f"### Діагностика {split} / {source}"
                    + (" (епізоди фібриляції)" if source == "AFDB" else "")
                )
                lines.extend(
                    [
                        title,
                        "",
                        f"- чутливість = `{float(x['episode_sensitivity']):.4f}`",
                        f"- хибні/год = `{float(x['false_alerts_per_hour']):.4f}`",
                        f"- затримка median/p90 = `{float(x['latency_median_sec']):.2f}` / "
                        f"`{float(x['latency_p90_sec']):.2f}` с",
                        "",
                    ]
                )

    lines.extend(
        [
            "## Обмеження (обов’язково)",
            "",
            "- Шум у даних штучний (суміші NSTDB).",
            "- Дедуплікація повторних тривог не реалізована (refractory немає) — обмеження.",
            "- Офлайн-повтор використовує пороги класифікатора **0.10/0.70** (FINAL_CONFIG),",
            "  а прод-код досі **0.50/0.50**. Метрики описують офлайн-конфігурацію, не",
            "  розгорнуту систему.",
            "- «Година» = n_вікон × 2 / 3600 — година **відтвореного запису**. Тест містить",
            "  синтетичні шумові вікна і не є безперервним записом, тому FA/год не є",
            "  реальною клінічною частотою хибних тривог.",
            "- «Епізод» = серія вікон із часткою аритмії ≥ 0.05 за правилом розмітки;",
            "  короткі одиночні екстрасистоли теж дають «епізод». Це занижує чутливість і",
            "  не еквівалентно епізоду фібриляції. Анотації ритму PhysioNet не читались.",
            "- Затримку «сенсор → екран» не вимірювали (потрібен Docker); не вигадувати її",
            "  і не відтворювати «98 тривог за 14,85 хв».",
            "",
            "## Файли",
            "",
            "- `alarm_metrics.csv`, `latency.csv`, `operating_point.json`",
            "- `sens_vs_false_per_hour.png`, `latency_hist.png`",
            "- `facts.md`, `selection_rule.md`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--selection-rule",
        type=Path,
        default=DEFAULT_SELECTION_RULE,
    )
    p.add_argument(
        "--windows-oof",
        type=Path,
        default=Path("results_new/sqi/windows_oof.parquet"),
    )
    p.add_argument(
        "--windows-test",
        type=Path,
        default=Path("results_new/sqi/windows_test.parquet"),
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
    p.add_argument("--alignment", type=Path, default=DEFAULT_KSQI_ALIGNMENT)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    if not args.selection_rule.is_file():
        raise FileNotFoundError(
            f"Selection rule must exist before evaluation: {args.selection_rule}"
        )

    ksqi_thr = load_ksqi_threshold(args.alignment)
    logger.info("kSQI Youden threshold (OOF): %s", ksqi_thr)

    oof_windows = pd.read_parquet(args.windows_oof)
    test_windows = pd.read_parquet(args.windows_test)
    verify_alignment(oof_windows, pd.read_parquet(args.oof_preds), label="oof")
    verify_alignment(test_windows, pd.read_parquet(args.test_preds), label="test")
    if len(test_windows) != 29078:
        raise ValueError(f"Expected 29078 test windows, got {len(test_windows)}")

    oof = prepare_frame(oof_windows, ksqi_threshold=ksqi_thr)
    test = prepare_frame(test_windows, ksqi_threshold=ksqi_thr)

    logger.info("Evaluating OOF grid (all + AFDB + MIT-BIH)...")
    oof_rows = []
    for source in REPORT_SOURCES:
        oof_rows.append(evaluate_grid_on_frame(oof, split="oof", source=source))
    oof_metrics = pd.concat(oof_rows, ignore_index=True)

    operating = select_operating_point(oof_metrics)
    op_path = out / "operating_point.json"
    op_path.write_text(json.dumps(operating, indent=2), encoding="utf-8")
    logger.info("Wrote %s (selected=%s)", op_path, operating.get("selected"))

    # Test grid only after operating point is written.
    logger.info("Evaluating TEST grid (report only)...")
    test_rows = []
    for source in REPORT_SOURCES:
        test_rows.append(evaluate_grid_on_frame(test, split="test", source=source))
    test_metrics = pd.concat(test_rows, ignore_index=True)

    metrics = pd.concat([oof_metrics, test_metrics], ignore_index=True)
    metrics_path = out / "alarm_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    logger.info("Wrote %s (%d rows)", metrics_path, len(metrics))

    if operating.get("selected"):
        theta = float(operating["theta"])
        k = int(operating["k"])
        sqi_mode = str(operating["sqi_mode"])
        latency = pd.concat(
            [
                latency_rows_for_point(
                    oof, split="oof", theta=theta, k=k, sqi_mode=sqi_mode
                ),
                latency_rows_for_point(
                    test, split="test", theta=theta, k=k, sqi_mode=sqi_mode
                ),
            ],
            ignore_index=True,
        )
    else:
        # Still emit latency for diagnostic point so plots/README stay useful.
        theta = float(operating["diagnostic_theta"])
        k = int(operating["diagnostic_k"])
        sqi_mode = str(operating["diagnostic_sqi_mode"])
        latency = pd.concat(
            [
                latency_rows_for_point(
                    oof, split="oof", theta=theta, k=k, sqi_mode=sqi_mode
                ),
                latency_rows_for_point(
                    test, split="test", theta=theta, k=k, sqi_mode=sqi_mode
                ),
            ],
            ignore_index=True,
        )
    latency_path = out / "latency.csv"
    latency.to_csv(latency_path, index=False)

    plot_sens_vs_fa(metrics, operating, out / "sens_vs_false_per_hour.png")
    plot_latency_hist(latency, out / "latency_hist.png")
    write_readme(out / "README.md", operating=operating, metrics=metrics)
    logger.info("Done. Artifacts in %s", out)


if __name__ == "__main__":
    main()
