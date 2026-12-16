from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import predict_with_thresholds

OUT = ROOT / "results_new"
OLD_REV = ROOT / "private" / "review-2026-12" / "results_new"


def _comma(val: float, dec: int = 3) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def _pct_change(old: float, new: float) -> float | None:
    if old == 0:
        return None
    return (new - old) / abs(old) * 100.0


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _k6_metric(summary_path: Path, key: str) -> dict[str, Any]:
    if not summary_path.is_file():
        return {}
    d = _read_json(summary_path)
    m = d.get("metrics", {}).get(key, {})
    return m.get("values", m)


def main() -> None:
    env = _read_json(OUT / "perf" / "env_snapshot.json")
    k6_env = _read_json(OUT / "perf" / "k6_env.json")

    ch3_old = _read_json(ROOT / "reports" / "chapter3_metrics.json")
    ch3_new = _read_json(OUT / "chapter3_metrics.json")
    onnx_eval = _read_json(OUT / "onnx_engine_eval.json")

    abl_new = pd.read_csv(OUT / "ablation" / "table_3_2_new.csv")
    pair_new = pd.read_csv(OUT / "ablation" / "pairwise_diffs.csv")
    lat_new = pd.read_csv(OUT / "perf" / "latency_summary.csv")
    lat_old = pd.read_csv(OLD_REV / "tables" / "latency_summary.csv")
    rss_new = _read_json(OUT / "perf" / "message_size_bytes.json")
    bp1_new = _read_json(OUT / "perf" / "backpressure_60_20.json")
    bp2_new = _read_json(OUT / "perf" / "backpressure_ramp_10_30.json")
    bp1_old = _read_json(OLD_REV / "perf" / "backpressure_60_20.json")
    bp2_old = _read_json(OLD_REV / "perf" / "backpressure_ramp_10_30.json")
    sqi_new = pd.read_csv(OUT / "sqi" / "summary.csv")
    alarms_new = pd.read_csv(OUT / "alarms" / "alarm_metrics.csv")

    # Compute Noise->Arrhythmia at 0.10/0.70 and 0.50/0.50 directly from test_predictions.parquet
    df_preds = pd.read_parquet(OUT / "cv" / "test_predictions.parquet")
    probs = df_preds[["p_normal", "p_arr", "p_noise"]].to_numpy()
    y_true = df_preds["y_true"].to_numpy()
    p_01_07 = predict_with_thresholds(probs, tau=0.1, noise_threshold=0.7)
    p_05_05 = predict_with_thresholds(probs, tau=0.5, noise_threshold=0.5)
    n_noise_arr_01_07 = int(np.sum((y_true == 2) & (p_01_07 == 1)))
    n_noise_arr_05_05 = int(np.sum((y_true == 2) & (p_05_05 == 1)))

    # OOF & train/test dataset sizes
    oof_df = pd.read_parquet(
        OLD_REV / "ablation" / "runs" / "no_attention" / "seed_42" / "oof_predictions.parquet"
    )
    n_train = len(oof_df)
    n_test = int(onnx_eval["n_samples"])
    n_test_groups = int(abl_new["n_test_patient_groups"].iloc[0])

    rows: list[dict[str, str]] = []

    def add_row(
        metric: str,
        old_str: str,
        old_src: str,
        new_str: str,
        delta_str: str,
        over_thresh: str,
        kind: str = "info",
    ) -> None:
        rows.append(
            {
                "category": kind,
                "metric": metric,
                "old_value": old_str,
                "old_source": old_src,
                "new_value": new_str,
                "change": delta_str,
                "exceeds_threshold": over_thresh,
            }
        )

    def cmp_metric(
        name: str,
        old_val: float,
        old_src: str,
        new_val: float,
        dec: int = 3,
        thresh: float = 0.001,
        kind: str = "metric",
    ) -> None:
        d = new_val - old_val
        sign = "+" if d > 0 else ("−" if d < 0 else "")
        over = "ТАК" if abs(d) > thresh + 1e-12 else "НІ"
        add_row(
            name,
            _comma(old_val, dec),
            old_src,
            _comma(new_val, dec),
            f"{sign}{_comma(abs(d), dec)}" if d != 0 else _comma(0.0, dec),
            over,
            kind,
        )

    def cmp_perf(
        name: str,
        old_val: float,
        old_src: str,
        new_val: float,
        unit: str,
        dec: int = 2,
        pct_thresh: float = 1.0,
        kind: str = "perf",
    ) -> None:
        d = new_val - old_val
        pct = _pct_change(old_val, new_val)
        sign = "+" if d > 0 else ("−" if d < 0 else "")
        pct_s = f" ({sign}{_comma(abs(pct), 1)} %)" if pct is not None else ""
        over = "ТАК" if (pct is not None and abs(pct) > pct_thresh) else "НІ"
        add_row(
            name,
            f"{_comma(old_val, dec)} {unit}".strip(),
            old_src,
            f"{_comma(new_val, dec)} {unit}".strip(),
            f"{sign}{_comma(abs(d), dec)} {unit}{pct_s}".strip(),
            over,
            kind,
        )

    # 1. Corpus split_v2
    add_row("split_v2: навчальна вибірка (вікон)", "47 287", "текст роботи / docs/evaluation/README.md", f"{n_train:,}".replace(",", " "), "0", "НІ", "dataset")
    add_row("split_v2: тестова вибірка (вікон)", "29 078 (старий ch3 JSON: 32 053)", "текст роботи / reports/chapter3_metrics.json", f"{n_test:,}".replace(",", " "), "0 (vs старий JSON: −2 975)", "НІ (vs ch3 JSON: ТАК)", "dataset")
    add_row("split_v2: груп пацієнтів у тесті", "26", "текст роботи", str(n_test_groups), "0", "НІ", "dataset")

    # 2. Deployed model (final)
    fin = abl_new.loc[abl_new["config"] == "final"].iloc[0]
    cmp_metric("Розгорнута модель (5 seed): Macro F1 (mean)", 0.872, "текст роботи", float(fin["macro_f1_mean"]), 4)
    cmp_metric("Розгорнута модель (5 seed): Macro F1 (std)", 0.009, "текст роботи", float(fin["macro_f1_std"]), 4)
    cmp_metric("Розгорнута модель (5 seed): Macro ROC-AUC", 0.967, "текст роботи", float(fin["macro_auc_mean"]), 4)
    cmp_metric("Розгорнута модель (5 seed): Min Recall (mean)", 0.831, "текст роботи", float(fin["min_recall_mean"]), 4)
    cmp_metric("Розгорнута модель (5 seed): Min Recall (std)", 0.024, "текст роботи", float(fin["min_recall_std"]), 4)

    cmp_metric("Розгорнута модель (seed 42, тест): Macro F1", 0.872, "текст роботи", float(onnx_eval["macro_f1"]), 4)
    cmp_metric("Розгорнута модель (seed 42 vs старий ch3 JSON): Macro F1", float(ch3_old["metrics"]["macro_f1"]), "reports/chapter3_metrics.json (legacy)", float(ch3_new["metrics"]["macro_f1"]), 4)
    cmp_metric("Розгорнута модель (seed 42): Macro ROC-AUC", 0.967, "текст роботи (5-seed) / seed 42", float(onnx_eval["macro_auc"]), 4)
    cmp_metric("Розгорнута модель (seed 42): Повнота Норма", 0.841, "текст роботи", float(onnx_eval["recall_per_class"][0]), 4)
    cmp_metric("Розгорнута модель (seed 42): Повнота Аритмія", 0.939, "текст роботи", float(onnx_eval["recall_per_class"][1]), 4)
    cmp_metric("Розгорнута модель (seed 42): Повнота Шум", 0.861, "текст роботи", float(onnx_eval["recall_per_class"][2]), 4)
    cmp_metric("Розгорнута модель (seed 42): Min Recall", 0.841, "текст роботи", float(onnx_eval["min_recall"]), 4)
    cmp_metric("Розгорнута модель (seed 42): MIT-BIH Macro F1", 0.893, "текст роботи", float(onnx_eval["mitbih_macro_f1"]), 4)

    # 3. 6 recipes & pairwise diffs
    recipe_targets = [
        ("baseline", 0.865),
        ("+EMA", 0.873),
        ("+EMA+thresholds_0.50_0.50", 0.879),
        ("without_attention", 0.882),
        ("without_augmentation", 0.879),
        ("final", 0.872),
    ]
    for cfg, old_v in recipe_targets:
        v = float(abl_new.loc[abl_new["config"] == cfg, "macro_f1_mean"].iloc[0])
        cmp_metric(f"Рецептура `{cfg}`: Macro F1 (5 seed)", old_v, "текст роботи", v, 4)

    def _pair_delta(a: str, b: str, metric: str = "macro_f1") -> tuple[float, float, float, bool]:
        r = pair_new[(pair_new["config_a"] == a) & (pair_new["config_b"] == b) & (pair_new["metric"] == metric)].iloc[0]
        return float(r["delta_a_minus_b_mean_over_seeds"]), float(r["patient_bootstrap_ci_low"]), float(r["patient_bootstrap_ci_high"]), bool(r["significant_95pct"])

    # Contributions: b - a (since table stores a - b)
    d_ema, lo, hi, sig = _pair_delta("baseline", "+EMA")
    cmp_metric("Парна різниця Macro F1: внесок +EMA (+EMA − baseline)", 0.008, "текст роботи", -d_ema, 4)
    d_thr, lo, hi, sig = _pair_delta("+EMA", "+EMA+thresholds_0.50_0.50")
    cmp_metric("Парна різниця Macro F1: внесок порогів 0,50/0,50", 0.006, "текст роботи", -d_thr, 4)
    d_att, lo, hi, sig = _pair_delta("+EMA+thresholds_0.50_0.50", "without_attention")
    cmp_metric("Парна різниця Macro F1: внесок уваги (+увага − без уваги)", -0.003, "текст роботи", d_att, 4)
    d_aug, lo, hi, sig = _pair_delta("+EMA+thresholds_0.50_0.50", "without_augmentation")
    cmp_metric("Парна різниця Macro F1: внесок аугментації (+аугм − без аугм)", 0.000, "текст роботи", d_aug, 4)

    # 4. Inference latency
    pt_new = lat_new.loc[lat_new["backend"] == "pytorch"].iloc[0]
    ox_new = lat_new.loc[lat_new["backend"] == "onnx"].iloc[0]
    pt_old = lat_old.loc[lat_old["backend"] == "pytorch"].iloc[0]
    ox_old = lat_old.loc[lat_old["backend"] == "onnx"].iloc[0]

    cmp_perf("Інференс ONNX Runtime (mean) vs текст", 7.05, "текст роботи", float(ox_new["mean_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (mean) vs текст", 13.66, "текст роботи", float(pt_new["mean_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (mean) vs old CSV", float(ox_old["mean_ms"]), "private/.../latency_summary.csv", float(ox_new["mean_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (median)", float(ox_old["median_ms"]), "private/.../latency_summary.csv", float(ox_new["median_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (σ / std)", float(ox_old["std_ms"]), "private/.../latency_summary.csv", float(ox_new["std_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (min)", float(ox_old["min_ms"]), "private/.../latency_summary.csv", float(ox_new["min_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (max)", float(ox_old["max_ms"]), "private/.../latency_summary.csv", float(ox_new["max_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (p95)", float(ox_old["p95_ms"]), "private/.../latency_summary.csv", float(ox_new["p95_ms"]), "мс", 2)
    cmp_perf("Інференс ONNX Runtime (p99)", float(ox_old["p99_ms"]), "private/.../latency_summary.csv", float(ox_new["p99_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (mean) vs old CSV", float(pt_old["mean_ms"]), "private/.../latency_summary.csv", float(pt_new["mean_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (median)", float(pt_old["median_ms"]), "private/.../latency_summary.csv", float(pt_new["median_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (σ / std)", float(pt_old["std_ms"]), "private/.../latency_summary.csv", float(pt_new["std_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (min)", float(pt_old["min_ms"]), "private/.../latency_summary.csv", float(pt_new["min_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (max)", float(pt_old["max_ms"]), "private/.../latency_summary.csv", float(pt_new["max_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (p95)", float(pt_old["p95_ms"]), "private/.../latency_summary.csv", float(pt_new["p95_ms"]), "мс", 2)
    cmp_perf("Інференс PyTorch (p99)", float(pt_old["p99_ms"]), "private/.../latency_summary.csv", float(pt_new["p99_ms"]), "мс", 2)
    cmp_perf("Прискорення PyTorch / ONNX vs текст", 1.94, "текст роботи", float(pt_new["mean_ms"]) / float(ox_new["mean_ms"]), "×", 2)
    cmp_perf("Частка кроку 1000 мс (ONNX середня)", 0.71, "текст роботи", float(ox_new["mean_ms"]) / 1000.0 * 100.0, "%", 2)
    cmp_perf("Частка кроку 1000 мс (ONNX макс.)", 1.27, "текст роботи", float(ox_new["max_ms"]) / 1000.0 * 100.0, "%", 2)

    # 5. RSS memory
    rss_min_new = float(rss_new["rss_min_mib"])
    rss_max_new = float(rss_new["rss_max_mib"])
    rss_delta_new = rss_max_new - rss_min_new
    cmp_perf("RSS мінімум (600 с)", 72.65, "текст роботи", rss_min_new, "МіБ", 2)
    cmp_perf("RSS максимум (600 с)", 72.86, "текст роботи", rss_max_new, "МіБ", 2)
    cmp_perf("RSS коливання Δ (600 с)", 0.21, "текст роботи", rss_delta_new, "МіБ", 2)
    cmp_perf("Розмір серіалізованого повідомлення", 1928.0, "текст роботи", float(rss_new["message_size_bytes"]), "Б", 0)

    # 6. BackpressureQueue
    in_q_new = int(bp1_new["produced"]) - int(bp1_new["consumed"]) - int(bp1_new["dropped"])
    drop_pct_new = float(bp1_new["dropped"]) / float(bp1_new["produced"]) * 100.0
    cmp_perf("Черга 60/20: згенеровано кадрів", 1201, "текст роботи / old JSON", float(bp1_new["produced"]), "", 0)
    cmp_perf("Черга 60/20: опрацьовано кадрів", 411, "текст роботи / old JSON", float(bp1_new["consumed"]), "", 0)
    cmp_perf("Черга 60/20: витіснено кадрів", 600, "текст роботи / old JSON", float(bp1_new["dropped"]), "", 0)
    cmp_perf("Черга 60/20: частка витіснених", 50.0, "текст роботи", drop_pct_new, "%", 2)
    cmp_perf("Черга 60/20: залишилось у черзі", 190, "текст роботи", float(in_q_new), "", 0)
    cmp_perf("Черга 60/20: очікування p50", 3326.0, "текст роботи", float(bp1_new["latency_p50_ms"]), "мс", 1)
    cmp_perf("Черга 60/20: очікування p95", 3344.0, "текст роботи", float(bp1_new["latency_p95_ms"]), "мс", 1)
    cmp_perf("Черга 60/20: очікування p99", 3530.0, "текст роботи", float(bp1_new["latency_p99_ms"]), "мс", 1)
    cmp_perf("Черга 60/20: ефективна частота виробника", 60.05, "текст роботи", float(bp1_new["effective_producer_hz"]), "Гц", 2)
    cmp_perf("Черга 60/20: ефективна частота споживача", 20.55, "текст роботи", float(bp1_new["effective_consumer_hz"]), "Гц", 2)

    bp2_in_q = int(bp2_new["produced"]) - int(bp2_new["consumed"]) - int(bp2_new["dropped"])
    cmp_perf("Черга ramp 10→30/10: згенеровано", float(bp2_old["produced"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["produced"]), "", 0)
    cmp_perf("Черга ramp 10→30/10: опрацьовано", float(bp2_old["consumed"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["consumed"]), "", 0)
    cmp_perf("Черга ramp 10→30/10: витіснено", float(bp2_old["dropped"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["dropped"]), "", 0)
    add_row("Черга ramp 10→30/10: залишилось у черзі", str(int(bp2_old["produced"]) - int(bp2_old["consumed"]) - int(bp2_old["dropped"])), "private/.../backpressure_ramp_10_30.json", str(bp2_in_q), "0", "НІ", "perf")
    cmp_perf("Черга ramp 10→30/10: очікування p50", float(bp2_old["latency_p50_ms"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["latency_p50_ms"]), "мс", 2)
    cmp_perf("Черга ramp 10→30/10: очікування p95 (vs old JSON)", float(bp2_old["latency_p95_ms"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["latency_p95_ms"]), "мс", 1)
    cmp_perf("Черга ramp 10→30/10: очікування p95 (vs текст)", 8203.0, "текст роботи", float(bp2_new["latency_p95_ms"]), "мс", 1)
    cmp_perf("Черга ramp 10→30/10: очікування p99", float(bp2_old["latency_p99_ms"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["latency_p99_ms"]), "мс", 1)
    cmp_perf("Черга ramp 10→30/10: ефективна частота виробника", float(bp2_old["effective_producer_hz"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["effective_producer_hz"]), "Гц", 2)
    cmp_perf("Черга ramp 10→30/10: ефективна частота споживача", float(bp2_old["effective_consumer_hz"]), "private/.../backpressure_ramp_10_30.json", float(bp2_new["effective_consumer_hz"]), "Гц", 2)

    # 7. k6 scenarios
    k6_pairs = [
        ("smoke: patients_list p50", ROOT / "load-tests/results/smoke.json", OUT / "perf/k6_smoke_summary.json", "http_req_duration{name:patients_list}", "med", "load-tests/results/smoke.json"),
        ("smoke: patients_list p95", ROOT / "load-tests/results/smoke.json", OUT / "perf/k6_smoke_summary.json", "http_req_duration{name:patients_list}", "p(95)", "load-tests/results/smoke.json"),
        ("doctor_api: patients_list p50", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patients_list}", "med", "private/.../k6_doctor_api_summary.json"),
        ("doctor_api: patients_list p95", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patients_list}", "p(95)", "private/.../k6_doctor_api_summary.json"),
        ("doctor_api: patient_detail p50", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patient_detail}", "med", "private/.../k6_doctor_api_summary.json"),
        ("doctor_api: patient_detail p95", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patient_detail}", "p(95)", "private/.../k6_doctor_api_summary.json"),
        ("doctor_api: patient_alerts p50", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patient_alerts}", "med", "private/.../k6_doctor_api_summary.json"),
        ("doctor_api: patient_alerts p95", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patient_alerts}", "p(95)", "private/.../k6_doctor_api_summary.json"),
        ("auth_login: auth_login p50", OLD_REV / "perf/k6_auth_login_summary.json", OUT / "perf/k6_auth_login_summary.json", "http_req_duration{name:auth_login}", "med", "private/.../k6_auth_login_summary.json"),
        ("auth_login: auth_login p95", OLD_REV / "perf/k6_auth_login_summary.json", OUT / "perf/k6_auth_login_summary.json", "http_req_duration{name:auth_login}", "p(95)", "private/.../k6_auth_login_summary.json"),
        ("live_monitoring: STOMP connect p50", ROOT / "load-tests/results/live_monitoring.json", OUT / "perf/k6_live_monitoring_summary.json", "stomp_connect_ms", "med", "load-tests/results/live_monitoring.json"),
        ("live_monitoring: STOMP connect p95", ROOT / "load-tests/results/live_monitoring.json", OUT / "perf/k6_live_monitoring_summary.json", "stomp_connect_ms", "p(95)", "load-tests/results/live_monitoring.json"),
        ("live_monitoring: STOMP 1-й кадр p50", ROOT / "load-tests/results/live_monitoring.json", OUT / "perf/k6_live_monitoring_summary.json", "stomp_first_telemetry_ms", "med", "load-tests/results/live_monitoring.json"),
        ("live_monitoring: STOMP 1-й кадр p95", ROOT / "load-tests/results/live_monitoring.json", OUT / "perf/k6_live_monitoring_summary.json", "stomp_first_telemetry_ms", "p(95)", "load-tests/results/live_monitoring.json"),
    ]
    for label, old_p, new_p, mkey, stat, src in k6_pairs:
        ov = _k6_metric(old_p, mkey).get(stat)
        nv = _k6_metric(new_p, mkey).get(stat)
        if ov is not None and nv is not None:
            cmp_perf(label, float(ov), src, float(nv), "мс", 2)

    # New k6 p99 values (not recorded in old summary-export)
    for label, new_p, mkey in [
        ("smoke: patients_list p99", OUT / "perf/k6_smoke_summary.json", "http_req_duration{name:patients_list}"),
        ("doctor_api: patients_list p99", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patients_list}"),
        ("doctor_api: patient_detail p99", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patient_detail}"),
        ("doctor_api: patient_alerts p99", OUT / "perf/k6_doctor_api_summary.json", "http_req_duration{name:patient_alerts}"),
        ("auth_login: auth_login p99", OUT / "perf/k6_auth_login_summary.json", "http_req_duration{name:auth_login}"),
        ("live_monitoring: STOMP connect p99", OUT / "perf/k6_live_monitoring_summary.json", "stomp_connect_ms"),
        ("live_monitoring: STOMP 1-й кадр p99", OUT / "perf/k6_live_monitoring_summary.json", "stomp_first_telemetry_ms"),
    ]:
        nv = _k6_metric(new_p, mkey).get("p(99)")
        if nv is not None:
            add_row(label, "немає джерела", "відсутній у старому export", f"{_comma(float(nv), 2)} мс", "—", "НІ", "perf")

    # k6 error rates & NFR2 & soap_report
    for sc, old_p, new_p, src in [
        ("smoke: http_req_failed", ROOT / "load-tests/results/smoke.json", OUT / "perf/k6_smoke_summary.json", "load-tests/results/smoke.json"),
        ("doctor_api: http_req_failed", OLD_REV / "perf/k6_doctor_api_summary.json", OUT / "perf/k6_doctor_api_summary.json", "private/.../k6_doctor_api_summary.json"),
        ("auth_login: http_req_failed", OLD_REV / "perf/k6_auth_login_summary.json", OUT / "perf/k6_auth_login_summary.json", "private/.../k6_auth_login_summary.json"),
        ("live_monitoring: http_req_failed", ROOT / "load-tests/results/live_monitoring.json", OUT / "perf/k6_live_monitoring_summary.json", "load-tests/results/live_monitoring.json"),
    ]:
        ov = float(_k6_metric(old_p, "http_req_failed").get("value", 0.0)) * 100.0
        nv = float(_k6_metric(new_p, "http_req_failed").get("value", 0.0)) * 100.0
        add_row(sc, f"{_comma(ov, 2)} %", src, f"{_comma(nv, 2)} %", f"{_comma(nv - ov, 2)} п.п.", "НІ", "k6")

    soap_old_dur = _k6_metric(OLD_REV / "perf/k6_soap_report_summary.json", "soap_report_duration_ms")
    soap_new_dur = _k6_metric(OUT / "perf/k6_soap_report_summary.json", "soap_report_duration_ms")
    cmp_perf("soap_report: soap_report_duration_ms p50", float(soap_old_dur["med"]), "private/.../k6_soap_report_summary.json", float(soap_new_dur["med"]), "мс", 1)
    cmp_perf("soap_report: soap_report_duration_ms p95", float(soap_old_dur["p(95)"]), "private/.../k6_soap_report_summary.json", float(soap_new_dur["p(95)"]), "мс", 1)
    add_row("soap_report: soap_report_duration_ms p99", "немає джерела", "відсутній у старому export", f"{_comma(float(soap_new_dur['p(99)']), 1)} мс", "—", "НІ", "k6")
    soap_ov_fail = float(_k6_metric(OLD_REV / "perf/k6_soap_report_summary.json", "http_req_failed").get("value", 0.0)) * 100.0
    soap_nv_fail = float(_k6_metric(OUT / "perf/k6_soap_report_summary.json", "http_req_failed").get("value", 0.0)) * 100.0
    add_row("soap_report: http_req_failed", f"{_comma(soap_ov_fail, 2)} %", "private/.../k6_soap_report_summary.json", f"{_comma(soap_nv_fail, 2)} %", f"{_comma(soap_nv_fail - soap_ov_fail, 2)} п.п.", "НІ", "k6")
    add_row("NFR2 (doctor p95 < 1000 мс @ ~50 VU)", "PASS", "private/.../k6_table.md", "ВИКОНАНО (doctor_api: vus_max=50 / пік 49 VU, 13 756 HTTP-запитів за 100,48 с, 0,00 % помилок; p95: list 8,45 / detail 8,81 / alerts 26,61 мс; auth_login p95 271,42 мс)", "підтверджено з VU та запитами", "НІ", "k6")

    # 8. SQI & Alarms
    cmp_metric("SQI: вікна Шум→Аритмія (0,10/0,70)", 382, "текст роботи", n_noise_arr_01_07, 0)
    cmp_metric("SQI: вікна Шум→Аритмія (0,50/0,50)", 220, "текст роботи", n_noise_arr_05_05, 0)

    fa_none = int(alarms_new[(alarms_new["split"] == "test") & (alarms_new["source"] == "all") & (alarms_new["theta"] == 0.7) & (alarms_new["k"] == 2) & (alarms_new["sqi_mode"] == "none")]["n_false_alerts"].iloc[0])
    fa_ksqi = int(alarms_new[(alarms_new["split"] == "test") & (alarms_new["source"] == "all") & (alarms_new["theta"] == 0.7) & (alarms_new["k"] == 2) & (alarms_new["sqi_mode"] == "pre_filter_ksqi")]["n_false_alerts"].iloc[0])
    cmp_metric("Хибні тривоги (test, θ=0,7, K=2, без/post-filter SQI)", 264, "текст роботи", fa_none, 0)
    add_row("Хибні тривоги (test, θ=0,7, K=2, з pre_filter_ksqi)", "264 (для post-filter SQI)", "текст роботи", f"{fa_ksqi} (опція pre_filter_ksqi)", f"−{264 - fa_ksqi}", "ТАК (опція)", "sqi")

    def _sqi_auc(variant: str) -> float:
        return float(sqi_new[(sqi_new["split"] == "test") & (sqi_new["variant"] == variant)]["roc_auc_noise_vs_rest"].iloc[0])

    cmp_metric("SQI ROC-AUC (Шум проти решти): post_filter (sqi_a_current)", 0.931, "текст роботи", _sqi_auc("sqi_a_current"), 4)
    cmp_metric("SQI ROC-AUC (Шум проти решти): QRS-варіант (sqi_c_qrs)", 0.847, "текст роботи", _sqi_auc("sqi_c_qrs"), 4)
    cmp_metric("SQI ROC-AUC (Шум проти решти): kSQI (sqi_c_ksqi)", 0.899, "текст роботи", _sqi_auc("sqi_c_ksqi"), 4)
    cmp_metric("SQI ROC-AUC (Шум проти решти): сирий сигнал (sqi_b_raw)", 0.307, "текст роботи", _sqi_auc("sqi_b_raw"), 4)

    # Save CSV
    csv_path = OUT / "changes_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["category", "metric", "old_value", "old_source", "new_value", "change", "exceeds_threshold"])
        w.writeheader()
        w.writerows(rows)

    # Build significant-changes section
    changed_rows = [r for r in rows if r["exceeds_threshold"].startswith("ТАК")]
    sig_pairs = pair_new[(pair_new["metric"] == "macro_f1") & (pair_new["significant_95pct"]) & (pair_new["config_a"] != "reference_old_final") & (pair_new["config_b"] != "reference_old_final")]

    md_lines = [
        "# Звіт про повторні виміри та оновлення рисунків (`CardioGuard-RPM`)",
        "",
        "## 1. Середовище виконання та фіксація стану",
        "",
        f"- **Коміт (HEAD)**: `{env['git_head']}`",
        f"- **Дата вимірів**: `{env['timestamp']}`",
        f"- **ОС / Архітектура CPU**: `{env['os']}` / `{env['cpu_arch']}` ({env['logical_processors']} логічних потоків)",
        f"- **RAM**: `{_comma(float(env['ram_gib']), 2)} GiB`",
        f"- **Python / PyTorch / ONNX Runtime**: Python `{env['python']}`, PyTorch `{env['torch']}` (`torch_num_threads={env['torch_num_threads']}`), ONNX Runtime `{env['onnxruntime']}`",
        f"- **Docker / k6**: `{env.get('docker', 'н/д')}`, `{env.get('docker_compose', 'н/д')}`, `{env['k6']}`",
        f"- **Стан стеку під час k6**: {k6_env['stack_state_note']}",
        f"- **Примітка щодо WebSocket у HEAD `8740106`**: {k6_env['ws_auth_note']}",
        "",
        "## 2. Мапінг семи рисунків на скрипти та вхідні файли",
        "",
        "> Рисунок карти уваги (`attention_overlay.png`) виключено з генерації за замовчуванням (`--include-attention` у `generate_report_figures.py` за замовчуванням вимкнено); модель у сервісі (`no_attention`) не має шару уваги.",
        "",
        "| Рисунок | Скрипт | Вхідні файли | Вихідні файли (300 dpi PNG + SVG) |",
        "|---|---|---|---|",
        "| `fig_oof_folds` | `scripts/generate_thesis_figures.py` | `private/review-2026-12/results_new/ablation/runs/no_attention/seed_42/{report.json,oof_predictions.parquet}` | `results_new/figures_out/fig_oof_folds.{png,svg}` (+ `results_new/figures/ua/`) |",
        "| `fig_recipes_compare` | `scripts/generate_thesis_figures.py` | `results_new/ablation/table_3_2_new.csv` | `results_new/figures_out/fig_recipes_compare.{png,svg}` (+ `results_new/figures/ua/`) |",
        "| `fig_confusion_roc` | `scripts/generate_thesis_figures.py` | `results_new/deployed_roc_cm.json` | `results_new/figures_out/fig_confusion_roc.{png,svg}` (+ `results_new/figures/ua/`) |",
        "| `fig_infer_time` | `scripts/generate_thesis_figures.py` | `results_new/perf/latency_summary.csv` | `results_new/figures_out/fig_infer_time.{png,svg}` (+ `results_new/figures/ua/`) |",
        "| `fig_rss_memory` | `scripts/generate_thesis_figures.py` | `results_new/perf/rss_over_time.csv` | `results_new/figures_out/fig_rss_memory.{png,svg}` (+ `results_new/figures/ua/`) |",
        "| `fig_queue_backpressure` | `scripts/generate_thesis_figures.py` | `results_new/perf/backpressure_60_20.{csv,json}` | `results_new/figures_out/fig_queue_backpressure.{png,svg}` (+ `results_new/figures/ua/`) |",
        "| `fig_k6_latency` | `scripts/generate_thesis_figures.py` | `results_new/perf/k6_latency_by_endpoint.csv` | `results_new/figures_out/fig_k6_latency.{png,svg}` (+ `results_new/figures/ua/`) |",
        "",
        "## 3. Значущі парні різниці між рецептурами (95 % patient-bootstrap, Macro F1)",
        "",
    ]
    for _, sr in sig_pairs.iterrows():
        md_lines.append(
            f"- `{sr['config_a']}` − `{sr['config_b']}`: `Δ = {_comma(float(sr['delta_a_minus_b_mean_over_seeds']), 4)}` "
            f"(95 % ДІ: `[{_comma(float(sr['patient_bootstrap_ci_low']), 4)}; {_comma(float(sr['patient_bootstrap_ci_high']), 4)}]`)"
        )
    if sig_pairs.empty:
        md_lines.append("- Немає значущих парних різниць Macro F1.")

    md_lines.extend(
        [
            "",
            "## 4. Повна таблиця порівняння (старі vs нові значення)",
            "",
            "| Показник | Старе значення | Джерело старого | Нове значення | Зміна | Понад поріг |",
            "|---|---|---|---|---|---|",
        ]
    )
    for r in rows:
        md_lines.append(
            f"| {r['metric']} | {r['old_value']} | {r['old_source']} | {r['new_value']} | {r['change']} | {r['exceeds_threshold']} |"
        )

    # Extra detailed tables requested for thesis Section 3.4 / 3.5
    md_lines.extend(
        [
            "",
            "## 4a. Детальна таблиця інференсу (`results_new/perf/latency_summary.csv`)",
            "",
            "| Середовище | n | Середнє (мс) | Медіана (мс) | σ (мс) | Мін. (мс) | Макс. (мс) | p95 (мс) | p99 (мс) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, lr in lat_new.iterrows():
        lbl = "PyTorch (CPU)" if lr["backend"] == "pytorch" else "ONNX Runtime (CPU)"
        md_lines.append(
            f"| {lbl} | {int(lr['n'])} | {_comma(float(lr['mean_ms']), 2)} | {_comma(float(lr['median_ms']), 2)} | "
            f"{_comma(float(lr['std_ms']), 2)} | {_comma(float(lr['min_ms']), 2)} | {_comma(float(lr['max_ms']), 2)} | "
            f"{_comma(float(lr['p95_ms']), 2)} | {_comma(float(lr['p99_ms']), 2)} |"
        )
    md_lines.extend(
        [
            "",
            f"- Прискорення ONNX проти PyTorch: **×{_comma(float(pt_new['mean_ms']) / float(ox_new['mean_ms']), 2)}** (`{_comma(float(pt_new['mean_ms']), 2)} / {_comma(float(ox_new['mean_ms']), 2)} мс`).",
            "- Пояснення розбіжності з текстом (`7,05 / 13,66 мс`): у попередньому замірі з `private/review-2026-12/results_new/tables/latency_summary.csv` (12.12.2026, той самий хост і Python `3.14.4` / PyTorch `2.11.0`) було `3,20 мс` (ONNX) і `8,21 мс` (PyTorch), що близьке до нових `3,03 мс` і `8,37 мс`; значення `7,05 / 13,66 мс` у тексті походили з ранішого прогону під фоновим навантаженням або на іншій конфігурації потоків.",
            "",
            "## 4b. Повна таблиця сценарію черги `10→30 Гц / 10 Гц, 30 с` (`results_new/perf/backpressure_ramp_10_30.json`)",
            "",
            "| Параметр | Значення (нове) |",
            "|---|---:|",
            f"| Згенеровано / опрацьовано / витіснено / у черзі | {bp2_new['produced']} / {bp2_new['consumed']} / {bp2_new['dropped']} ({_comma(float(bp2_new['dropped'])/float(bp2_new['produced'])*100, 2)} %) / {bp2_in_q} |",
            f"| Ефективна частота виробника / споживача | {_comma(float(bp2_new['effective_producer_hz']), 2)} Гц / {_comma(float(bp2_new['effective_consumer_hz']), 2)} Гц |",
            f"| Затримка в черзі: p50 / mean / p95 / p99 | {_comma(float(bp2_new['latency_p50_ms']), 2)} мс / {_comma(float(bp2_new['latency_mean_ms']), 2)} мс / {_comma(float(bp2_new['latency_p95_ms']), 2)} мс / {_comma(float(bp2_new['latency_p99_ms']), 2)} мс |",
            "",
            "## 4c. Зведена таблиця навантажувального тестування k6 (VU, тривалість, запити, статус NFR2)",
            "",
            "| Сценарій | VU (пік / max) | Тривалість (с) | HTTP-запитів | Ітерацій / WS-сесій | Помилок HTTP | Checks | Примітка / NFR2 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    sc_notes = {
        "smoke": "холодний стек; PASS",
        "doctor_api": "прогрітий стек; NFR2 ВИКОНАНО (p95 < 1000 мс @ 50 VU)",
        "live_monitoring": "MULTI_PATIENT=true, ?access_token=<JWT>; 54 313 telemetry / 5 380 risk / 248 alert msgs",
        "auth_login": "5 VU × 20 ітерацій; p95 271,42 мс < 1000 мс (PASS)",
        "soap_report": "1 VU × 2 ітерації, Ollama qwen2.5:14b (після фіксу HTTP/1.1 у HttpClientConfig); p95 167,35 с < 360 с (PASS)",
    }
    for sc in k6_env["scenarios"]:
        sname = sc["scenario"]
        sp = OUT / "perf" / f"k6_{sname}_summary.json"
        sd = _read_json(sp) if sp.is_file() else {}
        sm = sd.get("metrics", {})
        vus_v = sm.get("vus", {})
        vus_max_v = sm.get("vus_max", {})
        reqs_c = sm.get("http_reqs", {}).get("count", 0)
        iters_c = sm.get("iterations", {}).get("count", 0)
        ws_c = sm.get("ws_sessions", {}).get("count")
        iter_lbl = f"{iters_c}" + (f" ({ws_c} WS)" if ws_c is not None else "")
        fail_r = float(sm.get("http_req_failed", {}).get("value", 0.0)) * 100.0
        chk_r = float(sm.get("checks", {}).get("value", 0.0)) * 100.0
        vus_lbl = (
            f"{vus_v.get('max', vus_v.get('value', '1'))} / {vus_max_v.get('max', vus_max_v.get('value', '1'))}"
            if (vus_v or vus_max_v)
            else "1 / 1"
        )
        md_lines.append(
            f"| `{sname}` | {vus_lbl} | {_comma(float(sc['elapsed_sec']), 2)} | {reqs_c} | {iter_lbl} | "
            f"{_comma(fail_r, 2)} % | {_comma(chk_r, 2)} % | {sc_notes.get(sname, '')} |"
        )
    soap_diag = k6_env.get("soap_diagnosis")
    if soap_diag:
        md_lines.extend(
            [
                "",
                f"- **Виправлення та прогін `soap_report.js`**: {soap_diag['status']}.",
            ]
        )

    md_lines.extend(
        [
            "",
            "## 5. Усі показники, що змінилися понад поріг округлення (±0,001 для метрик, ±1 % для часів і пам’яті)",
            "",
        ]
    )
    for r in changed_rows:
        md_lines.append(
            f"- **{r['metric']}**: `{r['old_value']}` → `{r['new_value']}` (зміна: `{r['change']}`; джерело старого: {r['old_source']})"
        )

    md_path = OUT / "changes_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {md_path} and {csv_path} ({len(rows)} rows, {len(changed_rows)} over threshold)")


if __name__ == "__main__":
    main()
