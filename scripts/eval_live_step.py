from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AI_DSP_DIR = ROOT / "ai-dsp-service"
for p in (ROOT, AI_DSP_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import preprocess_data as pp
from app.dsp_pipeline import CAPACITY, INFERENCE_STEP, SQI_MODE_POST_FILTER, WINDOW_SAMPLES, ECGRingBuffer
from app.generator import _normalize_mitbih_amplitude
from app.inference_engine import CardioInferenceEngine
from eval_alarms import (
    DEFAULT_MERGE_GAP_SEC,
    LABEL_ARR,
    PRE_ALERT_FLOOR,
    SQI_MIN,
    AlertEvent,
    Episode,
    ReplayBundle,
    classify_risk_session4,
    predicted_noise_mask,
    summarize_event_replay,
)

logger = logging.getLogger(__name__)

DEFAULT_SPLIT = ROOT / "splits" / "split_v2.json"
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_MODEL = AI_DSP_DIR / "models" / "cardio_cnn_lstm.onnx"
DEFAULT_OUT_DIR = ROOT / "results_new" / "alarm_events"
DEFAULT_OP_FILE = DEFAULT_OUT_DIR / "operating_point_events.json"

LIVE_STEP_SEC = INFERENCE_STEP / float(pp.FS_TARGET)  # 1.0 s
LIVE_STEP_ORIG = int(round(LIVE_STEP_SEC * pp.FS_ORIG))  # 360 samples


def _load_test_mitbih_records(split_path: Path) -> list[int]:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    train_mit = {
        int(x.split(":", 1)[1])
        for x in payload["train_record_ids"]
        if str(x).startswith("MIT-BIH:")
    }
    test_mit = sorted(
        int(x.split(":", 1)[1])
        for x in payload["test_record_ids"]
        if str(x).startswith("MIT-BIH:")
    )
    if 201 in test_mit:
        raise ValueError("Record 201 is in training split and must NOT be evaluated!")
    overlap = set(test_mit) & train_mit
    if overlap:
        raise ValueError(f"Train/test MIT-BIH overlap detected: {sorted(overlap)}")
    return test_mit


def _replay_live_1s(
    record_id: int,
    df: pd.DataFrame,
    *,
    theta: float,
    k_live: int,
    sqi_barrier: bool,
    window_sec: float = pp.WINDOW_SEC,
) -> ReplayBundle:
    g = df.sort_values("window_start_100", kind="mergesort").reset_index(drop=True)
    starts = g["window_start_100"].to_numpy(dtype=np.int64)
    y_true = g["y_true"].to_numpy(dtype=np.int64)
    p_arr = g["p_arr"].to_numpy(dtype=np.float64)
    pred_noise = g["predicted_noise"].to_numpy(dtype=bool)
    sqi = g["sqi"].to_numpy(dtype=np.float64)
    n = len(g)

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
        t0 = float(starts[i]) / float(pp.FS_TARGET)
        episodes.append(Episode(record_id, i, j, t0))
        i = j + 1

    ep_member = np.full(n, -1, dtype=np.int64)
    for ep_i, ep in enumerate(episodes):
        ep_member[ep.start_idx : ep.end_idx + 1] = ep_i

    alerts: list[AlertEvent] = []
    streak = 0
    segment_id = 0
    prev_start: int | None = None
    for pos in range(n):
        start = int(starts[pos])
        if prev_start is not None and start != prev_start + INFERENCE_STEP:
            streak = 0
            segment_id += 1
        risk = classify_risk_session4(
            float(p_arr[pos]),
            predicted_noise=bool(pred_noise[pos]),
            sqi=float(sqi[pos]),
            sqi_barrier=sqi_barrier,
            theta=theta,
            pre_alert_floor=PRE_ALERT_FLOOR,
            sqi_min=SQI_MIN,
        )
        if risk == "CRITICAL":
            streak += 1
            if streak >= k_live:
                t_alert = float(start) / float(pp.FS_TARGET) + float(window_sec)
                alerts.append(
                    AlertEvent(
                        record_id=record_id,
                        trigger_pos=pos,
                        t_alert_sec=t_alert,
                        in_episode=bool(ep_member[pos] >= 0),
                        segment_id=segment_id,
                    )
                )
                streak = 0
        else:
            streak = 0
        prev_start = start

    latencies: list[float] = []
    for ep in episodes:
        first = next((a for a in alerts if ep.start_idx <= a.trigger_pos <= ep.end_idx), None)
        if first is not None:
            latencies.append(float(first.t_alert_sec - ep.t0_sec))

    return ReplayBundle(
        alerts=alerts,
        episodes=episodes,
        n_windows=n,
        detection_latency_sec=latencies,
    )


async def _run_record_through_service_path(
    record_id: int,
    raw_dir: Path,
    engine: CardioInferenceEngine,
) -> list[dict[str, object]]:
    csv_path = raw_dir / f"{record_id}.csv"
    ann_path = raw_dir / f"{record_id}annotations.txt"
    signal_orig = pp.load_ecg_signal(csv_path)
    annotations = pp.load_annotations(ann_path)
    signal_rs = pp.resample_signal(signal_orig)
    ann_idx = pp.remap_annotation_indices(
        annotations["Sample #"].to_numpy(dtype=np.int64),
        n_samples_new=signal_rs.shape[0],
    )
    sample_labels = pp.build_sample_label_timeline(
        n_samples=signal_rs.shape[0],
        ann_indices=ann_idx,
        ann_types=annotations["Type"].to_numpy(),
        ann_aux=annotations["Aux"].to_numpy(),
    )

    stream = _normalize_mitbih_amplitude(signal_rs)
    buf = ECGRingBuffer(capacity=CAPACITY, sqi_mode=SQI_MODE_POST_FILTER)

    rows: list[dict[str, object]] = []
    total = 0
    while total + INFERENCE_STEP <= stream.shape[0]:
        chunk = stream[total : total + INFERENCE_STEP]
        await buf.append_samples(chunk.tolist())
        total += INFERENCE_STEP
        if not await buf.consume_step(step=INFERENCE_STEP):
            continue
        win_start = total - WINDOW_SAMPLES
        win_end = total
        result = await buf.get_window_result()
        label = pp.label_window(sample_labels[win_start:win_end])
        if label is None:
            continue
        inf = engine.predict(result.tensor)
        rows.append(
            {
                "record_id": int(record_id),
                "window_start_100": int(win_start),
                "window_start": int(round(win_start * pp.FS_ORIG / pp.FS_TARGET)),
                "fs": int(pp.FS_ORIG),
                "y_true": int(label),
                "p_normal": float(inf.probabilities["NORMAL"]),
                "p_arr": float(inf.probabilities["ARRHYTHMIA"]),
                "p_noise": float(inf.probabilities["NOISE"]),
                "sqi": float(result.sqi),
                "unreliable": bool(result.unreliable),
                "latency_ms": float(inf.latency_ms),
            }
        )
    return rows


async def run_all(
    *,
    split_path: Path,
    raw_dir: Path,
    model_path: Path,
    out_dir: Path,
    op_file: Path,
) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    record_ids = _load_test_mitbih_records(split_path)
    logger.info(
        "Replaying %d held-out MIT-BIH test records (201 excluded) via ECGRingBuffer + CardioInferenceEngine...",
        len(record_ids),
    )
    engine = CardioInferenceEngine(model_path)
    logger.info("Loaded ONNX engine: %s", engine.describe())

    all_rows: list[dict[str, object]] = []
    for rid in record_ids:
        rec_rows = await _run_record_through_service_path(rid, raw_dir, engine)
        all_rows.extend(rec_rows)
        logger.info("Record %d: %d 1s windows", rid, len(rec_rows))

    df = pd.DataFrame(all_rows)
    df["predicted_noise"] = predicted_noise_mask(
        df["p_normal"].to_numpy(),
        df["p_arr"].to_numpy(),
        df["p_noise"].to_numpy(),
        tau_arr=engine.tau_arrhythmia,
        tau_noise=engine.tau_noise,
    )
    parquet_path = out_dir / "live_1s_windows.parquet"
    df.to_parquet(parquet_path, index=False)
    logger.info("Wrote %s (%d rows, elapsed=%.1fs)", parquet_path, len(df), time.time() - t0)

    points: list[tuple[float, int, str]] = [
        (0.70, 2, "base_theta0.70_Koff2"),
        (0.50, 3, "ref_theta0.50_Koff3"),
    ]
    if op_file.is_file():
        op = json.loads(op_file.read_text(encoding="utf-8"))
        pair = (float(op["theta"]), int(op["k"]))
        if all(not (np.isclose(p[0], pair[0]) and p[1] == pair[1]) for p in points):
            points.append((pair[0], pair[1], f"oof_selected_theta{pair[0]:.2f}_Koff{pair[1]}"))

    comp_rows: list[dict[str, object]] = []
    for theta, k_off, tag in points:
        k_equiv = (k_off - 1) * 2 + 1
        k_candidates = sorted({k_off, k_equiv})
        for k_live in k_candidates:
            kind = "duration_matched" if k_live == k_equiv else "naive_k_offline"
            for sqi_barrier in (False, True):
                bundles = [
                    _replay_live_1s(
                        int(rid),
                        grp,
                        theta=theta,
                        k_live=k_live,
                        sqi_barrier=sqi_barrier,
                    )
                    for rid, grp in df.groupby("record_id", sort=False)
                ]
                stats = summarize_event_replay(
                    bundles,
                    k=k_live,
                    merge_gap_sec=DEFAULT_MERGE_GAP_SEC,
                    step_sec=LIVE_STEP_SEC,
                )
                comp_rows.append(
                    {
                        "label": tag,
                        "theta": float(theta),
                        "k_offline": int(k_off),
                        "k_live": int(k_live),
                        "k_mapping": kind,
                        "sqi_barrier": bool(sqi_barrier),
                        "step_sec": LIVE_STEP_SEC,
                        **stats,
                    }
                )

    comp_df = pd.DataFrame(comp_rows)
    comp_path = out_dir / "live_step_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    summary = {
        "model": engine.describe(),
        "split": str(split_path),
        "n_records": len(record_ids),
        "record_ids": record_ids,
        "record_201_excluded": 201 not in record_ids,
        "n_windows_1s": int(len(df)),
        "step_sec": LIVE_STEP_SEC,
        "merge_gap_sec": DEFAULT_MERGE_GAP_SEC,
        "elapsed_sec": float(time.time() - t0),
        "formula": "K_live = (K_offline - 1) * 2 + 1",
    }
    sum_path = out_dir / "live_step_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s and %s", comp_path, sum_path)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    asyncio.run(
        run_all(
            split_path=DEFAULT_SPLIT,
            raw_dir=DEFAULT_RAW_DIR,
            model_path=DEFAULT_MODEL,
            out_dir=DEFAULT_OUT_DIR,
            op_file=DEFAULT_OP_FILE,
        )
    )


if __name__ == "__main__":
    main()
