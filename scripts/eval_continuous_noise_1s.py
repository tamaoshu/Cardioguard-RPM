from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import sosfiltfilt
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
AI_DSP_DIR = ROOT / "ai-dsp-service"
for p in (ROOT, AI_DSP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import preprocess_data as pp
from app.dsp_pipeline import (
    CAPACITY,
    F_LOW,
    FS,
    INFERENCE_STEP,
    ORDER,
    TRANSIENT_SAMPLES,
    WINDOW_SAMPLES,
    bandpass_filter,
    design_bandpass_sos,
    zscore_normalize,
)
from app.generator import _normalize_mitbih_amplitude
from eval_alarms import (
    DEFAULT_MERGE_GAP_SEC,
    LABEL_ARR,
    LABEL_NOISE,
    PRE_ALERT_FLOOR,
    SQI_MIN,
    AlertEvent,
    Episode,
    ReplayBundle,
    classify_risk_session4,
    group_alert_events,
    predicted_noise_mask,
)
from model import build_cardio_from_checkpoint
from prepare_extended_dataset import NSTDB_NOISE_TRACKS, SNR_REF_F_HIGH, load_nstdb_noise_tracks

logger = logging.getLogger(__name__)

SEEDS = (42, 43, 44, 45, 46)
BURST_SEC = 60
BURST_LEN = BURST_SEC * FS  # 6000 samples @ 100 Hz
BURST_SEP = 30 * FS  # 30 s separation between bursts
MAX_BURSTS_PER_RECORD = 6
BURST_SPECS: tuple[tuple[str, int], ...] = (
    ("bw", -6),
    ("em", -6),
    ("ma", -6),
    ("bw", 0),
    ("em", 0),
    ("ma", 0),
)
SEED = 20261224
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 20261212
DEFAULT_BAND_DIR = ROOT / "results_new" / "band"
DEFAULT_OUT = DEFAULT_BAND_DIR / "continuous_noise_1s"
DEFAULT_BREF_RUNS = (
    ROOT / "private" / "review-2026-12" / "results_new" / "ablation" / "runs" / "no_attention"
)
DEFAULT_ISO_FILE = ROOT / "results_new" / "band" / "comparison" / "iso_fa_selected_points.json"


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def _load_test_mitbih(split_path: Path) -> list[int]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    train_mit = {
        int(x.split(":", 1)[1]) for x in payload["train_record_ids"] if str(x).startswith("MIT-BIH:")
    }
    test_mit = sorted(
        int(x.split(":", 1)[1]) for x in payload["test_record_ids"] if str(x).startswith("MIT-BIH:")
    )
    if 201 in test_mit:
        raise ValueError("Record 201 is in training split and must NOT be evaluated!")
    if set(test_mit) & train_mit:
        raise ValueError("MIT-BIH train/test overlap detected!")
    return test_mit


def _find_clean_normal_spans(timeline: np.ndarray, *, max_spans: int = MAX_BURSTS_PER_RECORD) -> list[tuple[int, int]]:
    norm = timeline == pp.LABEL_NORMAL
    spans: list[tuple[int, int]] = []
    pos = 20 * FS
    end_limit = len(timeline) - 10 * FS
    while pos + BURST_LEN <= end_limit and len(spans) < max_spans:
        if norm[pos : pos + BURST_LEN].all():
            spans.append((pos, pos + BURST_LEN))
            pos += BURST_LEN + BURST_SEP
        else:
            pos += 5 * FS
    return spans


def _build_corrupted_streams(
    record_ids: list[int],
    raw_dir: Path,
    nstdb_dir: Path,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    tracks_raw = load_nstdb_noise_tracks(nstdb_dir)
    sos_ref40 = design_bandpass_sos(fs=FS, order=ORDER, f_low=F_LOW, f_high=SNR_REF_F_HIGH)
    sos_8 = design_bandpass_sos(fs=FS, order=ORDER, f_low=F_LOW, f_high=8.0)
    sos_40 = sos_ref40
    tracks_ref40 = {name: sosfiltfilt(sos_ref40, tr).astype(np.float64) for name, tr in tracks_raw.items()}

    rng = np.random.default_rng(SEED)
    burst_rows: list[dict[str, object]] = []
    meta_rows: list[dict[str, object]] = []
    X8_parts: list[np.ndarray] = []
    X40_parts: list[np.ndarray] = []
    spec_idx = 0

    for rid in record_ids:
        sig_orig = pp.load_ecg_signal(raw_dir / f"{rid}.csv")
        ann = pp.load_annotations(raw_dir / f"{rid}annotations.txt")
        sig_100 = pp.resample_signal(sig_orig).astype(np.float64, copy=True)
        ann_idx = pp.remap_annotation_indices(ann["Sample #"].to_numpy(dtype=np.int64), len(sig_100))
        sample_labels = pp.build_sample_label_timeline(
            len(sig_100), ann_idx, ann["Type"].to_numpy(), ann["Aux"].to_numpy()
        )

        # Inject contiguous 60s NSTDB test-half noise bursts BEFORE filtering.
        spans = _find_clean_normal_spans(sample_labels, max_spans=MAX_BURSTS_PER_RECORD)
        noise_mask = np.zeros(len(sig_100), dtype=bool)
        track_at_sample = np.full(len(sig_100), "", dtype="<U2")
        snr_at_sample = np.full(len(sig_100), 999, dtype=np.int32)
        burst_id_at = np.full(len(sig_100), -1, dtype=np.int32)

        sig_ref_clean = sosfiltfilt(sos_ref40, sig_100).astype(np.float64)
        for s0, s1 in spans:
            tr_name, snr_db = BURST_SPECS[spec_idx % len(BURST_SPECS)]
            spec_idx += 1
            tr_raw = tracks_raw[tr_name]
            tr_ref = tracks_ref40[tr_name]
            midpoint = tr_raw.shape[0] // 2  # TEST half only!
            high_excl = tr_raw.shape[0] - BURST_LEN + 1
            n_start = int(rng.integers(midpoint, high_excl))
            n_end = n_start + BURST_LEN

            rms_s = _rms(sig_ref_clean[s0:s1])
            rms_n = _rms(tr_ref[n_start:n_end])
            alpha = rms_s / (rms_n * (10.0 ** (float(snr_db) / 20.0)))
            sig_100[s0:s1] = sig_100[s0:s1] + alpha * tr_raw[n_start:n_end]

            bid = len(burst_rows)
            noise_mask[s0:s1] = True
            track_at_sample[s0:s1] = tr_name
            snr_at_sample[s0:s1] = snr_db
            burst_id_at[s0:s1] = bid
            burst_rows.append(
                {
                    "burst_id": bid,
                    "record_id": rid,
                    "start_100": s0,
                    "end_100": s1,
                    "duration_sec": BURST_SEC,
                    "noise_track": tr_name,
                    "noise_start": n_start,
                    "noise_half_midpoint": midpoint,
                    "snr_db": snr_db,
                    "alpha": alpha,
                }
            )

        # Match live service path: normalize amplitude, then sliding 1400-sample bandpass filter at step 100.
        stream = _normalize_mitbih_amplitude(sig_100)
        end_positions = np.arange(CAPACITY, len(stream) + 1, INFERENCE_STEP, dtype=np.int64)
        rec_x8: list[np.ndarray] = []
        rec_x40: list[np.ndarray] = []

        for end in end_positions:
            win_start = int(end) - WINDOW_SAMPLES
            win_end = int(end)
            buf_start = int(end) - CAPACITY
            buf_slice = stream[buf_start:win_end]

            noise_frac = float(np.mean(noise_mask[win_start:win_end]))
            in_pure_noise = bool(noise_mask[win_start:win_end].all())
            if noise_frac >= pp.NOISE_FRAC_MIN:
                y_true: int | None = LABEL_NOISE
            else:
                y_true = pp.label_window(sample_labels[win_start:win_end])
            if y_true is None:
                continue

            f8 = bandpass_filter(buf_slice, fs=FS, sos=sos_8)[TRANSIENT_SAMPLES:]
            f40 = bandpass_filter(buf_slice, fs=FS, sos=sos_40)[TRANSIENT_SAMPLES:]
            rec_x8.append(zscore_normalize(f8).astype(np.float32))
            rec_x40.append(zscore_normalize(f40).astype(np.float32))

            meta_rows.append(
                {
                    "record_id": rid,
                    "patient_group": str(rid),
                    "window_start_100": win_start,
                    "y_true": int(y_true),
                    "in_continuous_noise": in_pure_noise,
                    "burst_id": int(burst_id_at[win_start]) if in_pure_noise else -1,
                    "noise_track": str(track_at_sample[win_start]) if in_pure_noise else "",
                    "snr_db": int(snr_at_sample[win_start]) if in_pure_noise else 999,
                }
            )

        if rec_x8:
            X8_parts.append(np.stack(rec_x8, axis=0))
            X40_parts.append(np.stack(rec_x40, axis=0))
        logger.info("Record %d: %d bursts, %d 1s windows", rid, len(spans), len(rec_x8))

    X8 = np.concatenate(X8_parts, axis=0)
    X40 = np.concatenate(X40_parts, axis=0)
    return X8, X40, pd.DataFrame(meta_rows), pd.DataFrame(burst_rows)


@torch.no_grad()
def _predict_checkpoint(ckpt_path: Path, X: np.ndarray, device: torch.device, batch_size: int = 256) -> np.ndarray:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_cardio_from_checkpoint(ckpt, num_classes=3).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(X).unsqueeze(1)), batch_size=batch_size, shuffle=False)
    probs: list[np.ndarray] = []
    for (bx,) in loader:
        logits = model(bx.to(device))
        if isinstance(logits, tuple):
            logits = logits[0]
        probs.append(torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64))
    return np.concatenate(probs, axis=0)


def _replay_1s(
    meta_rec: pd.DataFrame,
    p_arr_rec: np.ndarray,
    pred_noise_rec: np.ndarray,
    *,
    theta: float,
    k_live: int,
) -> tuple[ReplayBundle, list[bool]]:
    starts = meta_rec["window_start_100"].to_numpy(dtype=np.int64)
    y_true = meta_rec["y_true"].to_numpy(dtype=np.int64)
    in_cont = meta_rec["in_continuous_noise"].to_numpy(dtype=bool)
    rid = int(meta_rec["record_id"].iloc[0])
    n = len(starts)

    episodes: list[Episode] = []
    i = 0
    while i < n:
        if int(y_true[i]) != LABEL_ARR:
            i += 1
            continue
        j = i
        while j + 1 < n and int(y_true[j + 1]) == LABEL_ARR:
            if int(starts[j + 1]) != int(starts[j]) + INFERENCE_STEP:
                break
            j += 1
        episodes.append(Episode(rid, i, j, float(starts[i]) / float(FS)))
        i = j + 1
    ep_member = np.full(n, -1, dtype=np.int64)
    for ep_i, ep in enumerate(episodes):
        ep_member[ep.start_idx : ep.end_idx + 1] = ep_i

    alerts: list[AlertEvent] = []
    alert_in_cont: list[bool] = []
    streak = 0
    segment_id = 0
    prev_start: int | None = None
    for pos in range(n):
        start = int(starts[pos])
        if prev_start is not None and start != prev_start + INFERENCE_STEP:
            streak = 0
            segment_id += 1
        risk = classify_risk_session4(
            float(p_arr_rec[pos]),
            predicted_noise=bool(pred_noise_rec[pos]),
            sqi=1.0,
            sqi_barrier=False,
            theta=theta,
            pre_alert_floor=PRE_ALERT_FLOOR,
            sqi_min=SQI_MIN,
        )
        if risk == "CRITICAL":
            streak += 1
            if streak >= k_live:
                alerts.append(
                    AlertEvent(
                        rid,
                        pos,
                        float(start) / float(FS) + pp.WINDOW_SEC,
                        bool(ep_member[pos] >= 0),
                        segment_id=segment_id,
                    )
                )
                alert_in_cont.append(bool(in_cont[pos]))
                streak = 0
        else:
            streak = 0
        prev_start = start

    return ReplayBundle(alerts=alerts, episodes=episodes, n_windows=n, detection_latency_sec=[]), alert_in_cont


def run_continuous_noise(
    *,
    raw_dir: Path,
    nstdb_dir: Path,
    split_path: Path,
    bref_runs_dir: Path,
    band_dir: Path,
    iso_file: Path,
    out_dir: Path,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    record_ids = _load_test_mitbih(split_path)
    logger.info("Building 1s continuous-noise test stream across %d MIT-BIH records (201 excluded)...", len(record_ids))
    X8, X40, meta, bursts = _build_corrupted_streams(record_ids, raw_dir, nstdb_dir)
    bursts.to_csv(out_dir / "burst_manifest.csv", index=False)

    pure_mask = meta["in_continuous_noise"].to_numpy(dtype=bool)
    noise_hours = float(pure_mask.sum()) / 3600.0
    total_hours = float(len(meta)) / 3600.0
    logger.info(
        "Stream ready: %d total 1s windows (%.2fh), %d pure continuous-noise 1s windows (%.3fh) across %d bursts (%d records)",
        len(meta),
        total_hours,
        int(pure_mask.sum()),
        noise_hours,
        len(bursts),
        bursts["record_id"].nunique(),
    )

    # Pre-split record indices for fast replay
    rec_slices: list[tuple[int, np.ndarray]] = []
    for rid in record_ids:
        idx = np.flatnonzero(meta["record_id"].to_numpy() == rid)
        if idx.size:
            rec_slices.append((rid, idx))

    own_points: dict[str, tuple[float, int]] = {"B_ref": (0.60, 5)}
    if iso_file.is_file():
        iso = json.loads(iso_file.read_text(encoding="utf-8"))
        for v in ("B8", "B40"):
            p = iso["own_optimal_points_oof"][v]
            own_points[v] = (float(p["theta"]), int(p["k_live"]))

    variants = (
        ("B_ref", bref_runs_dir, X8, 0.10, 0.70),
        ("B8", band_dir / "B8" / "runs", X8, 0.50, 0.50),
        ("B40", band_dir / "B40" / "runs", X40, 0.50, 0.50),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Inference device: %s", device)

    win_rows: list[dict[str, object]] = []
    track_rows: list[dict[str, object]] = []
    alarm_rows: list[dict[str, object]] = []

    # Per-patient arrays for paired bootstrap (overall pure noise & alarm false events in noise / full stream)
    groups_all = sorted(meta["patient_group"].astype(str).unique())
    gidx_all = {g: i for i, g in enumerate(groups_all)}
    mg_all = len(groups_all)
    groups_noise = sorted(meta.loc[pure_mask, "patient_group"].astype(str).unique())
    gidx_noise = {g: i for i, g in enumerate(groups_noise)}
    mg_n = len(groups_noise)
    pg_all = meta["patient_group"].astype(str).to_numpy()
    hours_total_by_group = np.zeros(mg_all, dtype=np.float64)
    for g in groups_all:
        hours_total_by_group[gidx_all[g]] = float((pg_all == g).sum()) / 3600.0
    hours_noise_by_group = np.zeros(mg_n, dtype=np.float64)
    for g in groups_noise:
        hours_noise_by_group[gidx_noise[g]] = float((pure_mask & (pg_all == g)).sum()) / 3600.0

    win_boot_stats: dict[str, dict[int, dict[str, np.ndarray]]] = {v[0]: {} for v in variants}
    alarm_boot_stats: dict[tuple[str, str], dict[int, dict[str, np.ndarray]]] = {}

    for variant, runs_dir, X_in, tau_arr, tau_noise in variants:
        own_th, own_kl = own_points[variant]
        alarm_configs = [
            ("live_theta0.70_Kl2", 0.70, 2),
            ("candidate_theta0.50_Kl2", 0.50, 2),
            ("dur_theta0.70_Kl3", 0.70, 3),
            ("oof_opt_duration_matched", own_th, own_kl),
        ]
        for cname, _, _ in alarm_configs:
            alarm_boot_stats[(variant, cname)] = {}

        for s in SEEDS:
            ckpt = runs_dir / f"seed_{s}" / "model_best.pt"
            probs = _predict_checkpoint(ckpt, X_in, device)
            pred_noise = predicted_noise_mask(
                probs[:, 0], probs[:, 1], probs[:, 2], tau_arr=tau_arr, tau_noise=tau_noise
            )
            preds = np.zeros(len(probs), dtype=np.int64)
            preds[probs[:, 1] >= tau_arr] = 1
            preds[pred_noise] = 2

            p_n = preds[pure_mask]
            n_tot = int(p_n.size)
            n_ok = int(np.sum(p_n == 2))
            n_arr = int(np.sum(p_n == 1))
            n_norm = int(np.sum(p_n == 0))
            win_rows.append(
                {
                    "variant": variant,
                    "seed": s,
                    "n_noise_windows": n_tot,
                    "recall_noise": float(n_ok / n_tot),
                    "false_arrhythmia_rate": float(n_arr / n_tot),
                    "false_normal_rate": float(n_norm / n_tot),
                }
            )

            # Per-group stats for pure-noise window bootstrap
            cnt = np.zeros(mg_n, dtype=np.float64)
            ok = np.zeros(mg_n, dtype=np.float64)
            arr = np.zeros(mg_n, dtype=np.float64)
            for gi, g in enumerate(groups_noise):
                gm = pure_mask & (pg_all == g)
                cnt[gi] = float(gm.sum())
                ok[gi] = float(np.sum(preds[gm] == 2))
                arr[gi] = float(np.sum(preds[gm] == 1))
            win_boot_stats[variant][s] = {"cnt": cnt, "ok": ok, "arr": arr}

            # Track × SNR breakdown
            pure_df = meta.loc[pure_mask, ["noise_track", "snr_db"]].reset_index(drop=True)
            for (tr, snr), sub_df in pure_df.groupby(["noise_track", "snr_db"]):
                idx = sub_df.index.to_numpy()
                pp_sub = p_n[idx]
                track_rows.append(
                    {
                        "variant": variant,
                        "seed": s,
                        "noise_track": str(tr),
                        "snr_db": int(snr),
                        "n_windows": int(idx.size),
                        "recall_noise": float(np.mean(pp_sub == 2)),
                        "false_arrhythmia_rate": float(np.mean(pp_sub == 1)),
                        "false_normal_rate": float(np.mean(pp_sub == 0)),
                    }
                )

            # Alarm replay at 1 s step
            for cname, th, k_live in alarm_configs:
                noise_trig = 0
                noise_fe = 0
                total_fe = 0
                n_ep = 0
                n_det = 0
                fe_noise_g = np.zeros(mg_n, dtype=np.float64)
                fe_total_g = np.zeros(mg_all, dtype=np.float64)
                ep_total_g = np.zeros(mg_all, dtype=np.float64)
                ep_det_g = np.zeros(mg_all, dtype=np.float64)

                for rid, idx in rec_slices:
                    bundle, a_in_c = _replay_1s(
                        meta.iloc[idx],
                        probs[idx, 1],
                        pred_noise[idx],
                        theta=th,
                        k_live=k_live,
                    )
                    rec_ep = len(bundle.episodes)
                    rec_det = sum(
                        1
                        for ep in bundle.episodes
                        if any(ep.start_idx <= a.trigger_pos <= ep.end_idx for a in bundle.alerts)
                    )
                    n_ep += rec_ep
                    n_det += rec_det
                    noise_trig += sum(1 for flag in a_in_c if flag)
                    events = group_alert_events(bundle.alerts, merge_gap_sec=DEFAULT_MERGE_GAP_SEC)
                    rec_fe_total = sum(1 for ev in events if ev.is_false)
                    total_fe += rec_fe_total
                    # Event counts as occurring inside continuous noise if it is false AND its first trigger lies inside continuous noise
                    trig_flag_by_pos = {a.trigger_pos: flag for a, flag in zip(bundle.alerts, a_in_c)}
                    ev_in_noise = sum(
                        1 for ev in events if ev.is_false and trig_flag_by_pos.get(ev.start_pos, False)
                    )
                    noise_fe += ev_in_noise
                    if str(rid) in gidx_all:
                        ai = gidx_all[str(rid)]
                        ep_total_g[ai] += float(rec_ep)
                        ep_det_g[ai] += float(rec_det)
                        fe_total_g[ai] += float(rec_fe_total)
                    if str(rid) in gidx_noise:
                        fe_noise_g[gidx_noise[str(rid)]] += float(ev_in_noise)

                alarm_boot_stats[(variant, cname)][s] = {
                    "fe_noise": fe_noise_g,
                    "hours": hours_noise_by_group,
                    "fe_total": fe_total_g,
                    "hours_total": hours_total_by_group,
                    "ep_total": ep_total_g,
                    "ep_det": ep_det_g,
                }
                alarm_rows.append(
                    {
                        "variant": variant,
                        "config": cname,
                        "theta": float(th),
                        "k_live": int(k_live),
                        "seed": s,
                        "noise_triggers": noise_trig,
                        "noise_false_events": noise_fe,
                        "noise_false_events_per_hour": float(noise_fe / noise_hours) if noise_hours > 0 else float("nan"),
                        "total_false_events": total_fe,
                        "total_false_events_per_hour": float(total_fe / total_hours) if total_hours > 0 else float("nan"),
                        "episode_sensitivity": float(n_det / n_ep) if n_ep > 0 else float("nan"),
                    }
                )
        logger.info("Finished 5-seed inference & 1s alarm replay for %s", variant)

    pd.DataFrame(win_rows).to_csv(out_dir / "noise_window_metrics.csv", index=False)
    pd.DataFrame(track_rows).to_csv(out_dir / "noise_by_track_snr.csv", index=False)
    pd.DataFrame(alarm_rows).to_csv(out_dir / "noise_alarm_metrics.csv", index=False)

    # Paired patient-group bootstrap (5-seed mean per draw) across the 13 noise-burst patients
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = [np.bincount(rng.integers(0, mg_n, size=mg_n), minlength=mg_n).astype(np.float64) for _ in range(BOOTSTRAP_SAMPLES)]
    ones = np.ones(mg_n, dtype=np.float64)

    boot_rows: list[dict[str, object]] = []
    for va, vb in (("B8", "B_ref"), ("B40", "B_ref"), ("B40", "B8")):
        for metric_key, num_key in (("recall_noise", "ok"), ("false_arrhythmia_rate", "arr")):
            pt_a = float(np.mean([np.dot(ones, win_boot_stats[va][s][num_key]) / np.dot(ones, win_boot_stats[va][s]["cnt"]) for s in SEEDS]))
            pt_b = float(np.mean([np.dot(ones, win_boot_stats[vb][s][num_key]) / np.dot(ones, win_boot_stats[vb][s]["cnt"]) for s in SEEDS]))
            diffs = []
            for cnt_d in draws:
                ma = np.mean([np.dot(cnt_d, win_boot_stats[va][s][num_key]) / np.dot(cnt_d, win_boot_stats[va][s]["cnt"]) for s in SEEDS])
                mb = np.mean([np.dot(cnt_d, win_boot_stats[vb][s][num_key]) / np.dot(cnt_d, win_boot_stats[vb][s]["cnt"]) for s in SEEDS])
                diffs.append(ma - mb)
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            boot_rows.append(
                {
                    "comparison": f"{va}_minus_{vb}",
                    "metric": f"delta_{metric_key}",
                    "config": "windows",
                    "n_patient_groups": mg_n,
                    "n_boot": BOOTSTRAP_SAMPLES,
                    "val_a": pt_a,
                    "val_b": pt_b,
                    "point_estimate": pt_a - pt_b,
                    "ci_low_95": float(lo),
                    "ci_high_95": float(hi),
                    "includes_null": bool(lo <= 0.0 <= hi),
                }
            )
        for cname in ("live_theta0.70_Kl2", "dur_theta0.70_Kl3", "oof_opt_duration_matched"):
            pt_a = float(np.mean([np.dot(ones, alarm_boot_stats[(va, cname)][s]["fe_noise"]) / np.dot(ones, alarm_boot_stats[(va, cname)][s]["hours"]) for s in SEEDS]))
            pt_b = float(np.mean([np.dot(ones, alarm_boot_stats[(vb, cname)][s]["fe_noise"]) / np.dot(ones, alarm_boot_stats[(vb, cname)][s]["hours"]) for s in SEEDS]))
            diffs = []
            for cnt_d in draws:
                ma = np.mean([np.dot(cnt_d, alarm_boot_stats[(va, cname)][s]["fe_noise"]) / np.dot(cnt_d, alarm_boot_stats[(va, cname)][s]["hours"]) for s in SEEDS])
                mb = np.mean([np.dot(cnt_d, alarm_boot_stats[(vb, cname)][s]["fe_noise"]) / np.dot(cnt_d, alarm_boot_stats[(vb, cname)][s]["hours"]) for s in SEEDS])
                diffs.append(ma - mb)
            lo, hi = np.quantile(diffs, [0.025, 0.975])
            boot_rows.append(
                {
                    "comparison": f"{va}_minus_{vb}",
                    "metric": "delta_noise_false_events_per_hour",
                    "config": cname,
                    "n_patient_groups": mg_n,
                    "n_boot": BOOTSTRAP_SAMPLES,
                    "val_a": pt_a,
                    "val_b": pt_b,
                    "point_estimate": pt_a - pt_b,
                    "ci_low_95": float(lo),
                    "ci_high_95": float(hi),
                    "includes_null": bool(lo <= 0.0 <= hi),
                }
            )

    # Deployment confirmation: B8 (theta=0.50, K_live=2) vs B-ref (theta=0.70, K_live=2)
    rng_all = np.random.default_rng(BOOTSTRAP_SEED)
    draws_all = [
        np.bincount(rng_all.integers(0, mg_all, size=mg_all), minlength=mg_all).astype(np.float64)
        for _ in range(BOOTSTRAP_SAMPLES)
    ]
    ones_all = np.ones(mg_all, dtype=np.float64)
    dep_a = ("B8", "candidate_theta0.50_Kl2")
    dep_b = ("B_ref", "live_theta0.70_Kl2")
    dep_label = "B8_0.50_Kl2_minus_B_ref_0.70_Kl2"
    dep_boot: dict[str, dict[str, object]] = {}

    for metric_name, num_key, den_key, d_list, w_ones, n_g in (
        ("delta_episode_sensitivity", "ep_det", "ep_total", draws_all, ones_all, mg_all),
        ("delta_total_false_events_per_hour", "fe_total", "hours_total", draws_all, ones_all, mg_all),
        ("delta_noise_false_events_per_hour", "fe_noise", "hours", draws, ones, mg_n),
    ):
        pt_a = float(
            np.mean(
                [
                    np.dot(w_ones, alarm_boot_stats[dep_a][s][num_key])
                    / np.dot(w_ones, alarm_boot_stats[dep_a][s][den_key])
                    for s in SEEDS
                ]
            )
        )
        pt_b = float(
            np.mean(
                [
                    np.dot(w_ones, alarm_boot_stats[dep_b][s][num_key])
                    / np.dot(w_ones, alarm_boot_stats[dep_b][s][den_key])
                    for s in SEEDS
                ]
            )
        )
        diffs = []
        for cnt_d in d_list:
            den_a = float(np.dot(cnt_d, alarm_boot_stats[dep_a][SEEDS[0]][den_key]))
            den_b = float(np.dot(cnt_d, alarm_boot_stats[dep_b][SEEDS[0]][den_key]))
            if den_a <= 0.0 or den_b <= 0.0:
                continue
            ma = np.mean(
                [
                    np.dot(cnt_d, alarm_boot_stats[dep_a][s][num_key])
                    / np.dot(cnt_d, alarm_boot_stats[dep_a][s][den_key])
                    for s in SEEDS
                ]
            )
            mb = np.mean(
                [
                    np.dot(cnt_d, alarm_boot_stats[dep_b][s][num_key])
                    / np.dot(cnt_d, alarm_boot_stats[dep_b][s][den_key])
                    for s in SEEDS
                ]
            )
            diffs.append(ma - mb)
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        row = {
            "comparison": dep_label,
            "metric": metric_name,
            "config": "deploy_B8_0.50_Kl2_vs_B_ref_0.70_Kl2",
            "n_patient_groups": n_g,
            "n_boot": int(len(diffs)),
            "val_a": pt_a,
            "val_b": pt_b,
            "point_estimate": pt_a - pt_b,
            "ci_low_95": float(lo),
            "ci_high_95": float(hi),
            "includes_null": bool(lo <= 0.0 <= hi),
        }
        boot_rows.append(row)
        dep_boot[metric_name] = row

    pd.DataFrame(boot_rows).to_csv(out_dir / "noise_bootstrap.csv", index=False)

    alarm_df = pd.DataFrame(alarm_rows)
    b8_dep = alarm_df[(alarm_df["variant"] == "B8") & (alarm_df["config"] == "candidate_theta0.50_Kl2")].sort_values("seed")
    bref_dep = alarm_df[(alarm_df["variant"] == "B_ref") & (alarm_df["config"] == "live_theta0.70_Kl2")].sort_values("seed")
    mean_sens_b8 = float(b8_dep["episode_sensitivity"].mean())
    mean_sens_bref = float(bref_dep["episode_sensitivity"].mean())
    mean_sens_diff = mean_sens_b8 - mean_sens_bref

    def _agg(df: pd.DataFrame) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for col in ("episode_sensitivity", "total_false_events_per_hour", "noise_false_events_per_hour", "total_false_events", "noise_false_events"):
            out[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std(ddof=1)) if len(df) > 1 else 0.0,
            }
        return out

    deploy_payload = {
        "comparison": "B8 (theta=0.50, K_live=2) vs B_ref (theta=0.70, K_live=2)",
        "seeds": list(SEEDS),
        "n_patient_groups_all": mg_all,
        "n_patient_groups_noise": mg_n,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "per_seed": {
            "B8_0.50_Kl2": b8_dep[["seed", "episode_sensitivity", "total_false_events_per_hour", "noise_false_events_per_hour", "total_false_events", "noise_false_events"]].to_dict(orient="records"),
            "B_ref_0.70_Kl2": bref_dep[["seed", "episode_sensitivity", "total_false_events_per_hour", "noise_false_events_per_hour", "total_false_events", "noise_false_events"]].to_dict(orient="records"),
        },
        "summary": {
            "B8_0.50_Kl2": _agg(b8_dep),
            "B_ref_0.70_Kl2": _agg(bref_dep),
        },
        "bootstrap": dep_boot,
        "mean_sensitivity_diff": mean_sens_diff,
        "sensitivity_gate_threshold": -0.03,
        "sensitivity_gate_pass": bool(mean_sens_diff >= -0.03),
    }
    (out_dir / "deploy_point_comparison.json").write_text(
        json.dumps(deploy_payload, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Deploy check B8(0.50,K2) vs B-ref(0.70,K2): sens %.4f vs %.4f (diff %+.4f, gate=%s), total FE/h %.3f vs %.3f, noise FE/h %.3f vs %.3f",
        mean_sens_b8,
        mean_sens_bref,
        mean_sens_diff,
        "PASS" if mean_sens_diff >= -0.03 else "FAIL",
        float(b8_dep["total_false_events_per_hour"].mean()),
        float(bref_dep["total_false_events_per_hour"].mean()),
        float(b8_dep["noise_false_events_per_hour"].mean()),
        float(bref_dep["noise_false_events_per_hour"].mean()),
    )

    summary = {
        "rule_file": "docs/evaluation/band_operating_point_rule.md",
        "record_ids": record_ids,
        "record_201_excluded": 201 not in record_ids,
        "n_records_with_bursts": int(bursts["record_id"].nunique()),
        "n_bursts": int(len(bursts)),
        "burst_duration_sec": BURST_SEC,
        "n_pure_noise_windows_1s": int(pure_mask.sum()),
        "continuous_noise_hours": noise_hours,
        "total_stream_windows_1s": int(len(meta)),
        "total_stream_hours": total_hours,
        "own_points_used": {k: {"theta": v[0], "k_live": v[1]} for k, v in own_points.items()},
        "elapsed_sec": float(time.time() - t0),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Done in %.1fs -> %s", time.time() - t0, out_dir)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Evaluate B-ref, B8, B40 on continuous NSTDB noise bursts at 1s step.")
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    p.add_argument("--nstdb-dir", type=Path, default=ROOT / "data" / "external" / "nstdb")
    p.add_argument("--split", type=Path, default=ROOT / "splits" / "split_v2.json")
    p.add_argument("--bref-runs-dir", type=Path, default=DEFAULT_BREF_RUNS)
    p.add_argument("--band-dir", type=Path, default=DEFAULT_BAND_DIR)
    p.add_argument("--iso-file", type=Path, default=DEFAULT_ISO_FILE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    run_continuous_noise(
        raw_dir=args.raw_dir,
        nstdb_dir=args.nstdb_dir,
        split_path=args.split,
        bref_runs_dir=args.bref_runs_dir,
        band_dir=args.band_dir,
        iso_file=args.iso_file,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
