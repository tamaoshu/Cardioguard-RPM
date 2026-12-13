"""Session 8b step 1: OOF episodes detected by legacy but missed by hysteresis."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ENGINE_DIR = Path(__file__).resolve().parent
for p in (ROOT, ENGINE_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from alarm_engine import HysteresisConfig, replay_record_hysteresis  # noqa: E402
from eval_alarms import Episode, replay_record  # noqa: E402
from metric_v2 import episode_end_sec, replay_hysteresis_with_states  # noqa: E402
from preprocess_data import WINDOW_SEC  # noqa: E402
from run_alarm_v2 import WINDOWS_OOF, SEED42_OOF, load_prepared  # noqa: E402
from sqi_analysis import expected_step_orig  # noqa: E402

logger = logging.getLogger(__name__)
OUT_DIR = Path("results_new/alarm_v2")


def _v1_detected(ep: Episode, alerts) -> bool:
    return any(ep.start_idx <= a.trigger_pos <= ep.end_idx for a in alerts)


def _same_hop_segment(
    starts: list[int], fs_ord: list[int], i: int, j: int
) -> bool:
    """True if indices i..j are contiguous hops (inclusive path)."""
    if i > j:
        return False
    for pos in range(i, j):
        fs = fs_ord[pos]
        if fs_ord[pos + 1] != fs:
            return False
        if starts[pos + 1] != starts[pos] + expected_step_orig(fs):
            return False
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Loading OOF only (no test)")
    frame = load_prepared(WINDOWS_OOF, SEED42_OOF, label="oof")

    hyst_cfg = HysteresisConfig(
        theta_in=0.5,
        theta_out=0.5,
        k=2,
        refractory=0,
        smooth="none",
        sqi_mode="none",
    )

    rows: list[dict] = []
    n_legacy_det = 0
    n_hyst_det = 0
    n_episodes = 0

    for rid, group in frame.groupby("record_id", sort=False):
        g = group.sort_values("window_start", kind="mergesort")
        starts_list = g["window_start"].tolist()
        fs_list = g["fs"].tolist()
        y_list = g["y_true"].tolist()
        p_list = g["p_arr"].tolist()
        noise_list = g["predicted_noise"].tolist()
        sqi_ones = [1.0] * len(g)

        leg = replay_record(
            int(rid),
            starts_list,
            fs_list,
            y_list,
            p_list,
            noise_list,
            sqi_ones,
            k=2,
            theta=0.5,
            sqi_barrier=False,
        )
        hyst_bundle, states, starts, fs_ord = replay_hysteresis_with_states(
            int(rid),
            starts_list,
            fs_list,
            y_list,
            p_list,
            noise_list,
            sqi_ones,
            config=hyst_cfg,
        )
        # Sanity: instrumented replay matches production hysteresis alerts.
        plain = replay_record_hysteresis(
            int(rid),
            starts_list,
            fs_list,
            y_list,
            p_list,
            noise_list,
            sqi_ones,
            config=hyst_cfg,
        )
        if [a.trigger_pos for a in plain.alerts] != [
            a.trigger_pos for a in hyst_bundle.alerts
        ]:
            raise RuntimeError(f"state-log replay diverged on record {rid}")

        for ep in leg.episodes:
            n_episodes += 1
            det_l = _v1_detected(ep, leg.alerts)
            det_h = _v1_detected(ep, hyst_bundle.alerts)
            if det_l:
                n_legacy_det += 1
            if det_h:
                n_hyst_det += 1
            if not (det_l and not det_h):
                continue

            t_ep_start = float(ep.t0_sec)
            t_ep_end = episode_end_sec(ep, starts, fs_ord)
            active_at_start = states[ep.start_idx] == "ACTIVE"

            # Last alert strictly before episode by t_alert, same hop segment.
            pre = [
                a
                for a in hyst_bundle.alerts
                if float(a.t_alert_sec) < t_ep_start
                and _same_hop_segment(starts, fs_ord, a.trigger_pos, ep.start_idx)
            ]
            if pre:
                last = pre[-1]
                lead_sec = t_ep_start - float(last.t_alert_sec)
                pre_alert = True
                pre_trigger_pos = int(last.trigger_pos)
                pre_t_alert = float(last.t_alert_sec)
            else:
                lead_sec = float("nan")
                pre_alert = False
                pre_trigger_pos = -1
                pre_t_alert = float("nan")

            # Also: any alert with trigger_pos before episode start (window index).
            pre_by_idx = [
                a
                for a in hyst_bundle.alerts
                if a.trigger_pos < ep.start_idx
                and _same_hop_segment(starts, fs_ord, a.trigger_pos, ep.start_idx)
            ]
            if pre_by_idx:
                last_idx = pre_by_idx[-1]
                trig_start_sec = float(starts[last_idx.trigger_pos]) / float(
                    max(fs_ord[last_idx.trigger_pos], 1)
                )
                lead_from_trigger_start_sec = t_ep_start - trig_start_sec
            else:
                lead_from_trigger_start_sec = float("nan")

            rows.append(
                {
                    "record_id": int(rid),
                    "episode_start_idx": int(ep.start_idx),
                    "episode_end_idx": int(ep.end_idx),
                    "t_ep_start_sec": t_ep_start,
                    "t_ep_end_sec": t_ep_end,
                    "pre_alert_before_episode": pre_alert,
                    "active_at_episode_start": active_at_start,
                    "lead_sec": lead_sec,
                    "pre_trigger_pos": pre_trigger_pos,
                    "pre_t_alert_sec": pre_t_alert,
                    "trigger_pos_before_episode": bool(pre_by_idx),
                    "lead_from_trigger_start_sec": lead_from_trigger_start_sec,
                    "state_at_episode_start": states[ep.start_idx],
                }
            )

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "diag_missed_oof.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Wrote %s (%d rows)", csv_path, len(df))

    n = len(df)
    n_active = int(df["active_at_episode_start"].sum()) if n else 0
    n_pre = int(df["pre_alert_before_episode"].sum()) if n else 0
    leads = df.loc[df["pre_alert_before_episode"], "lead_sec"].dropna()
    leads_trig = df.loc[
        df["trigger_pos_before_episode"], "lead_from_trigger_start_sec"
    ].dropna()

    def _dist(s: pd.Series) -> str:
        if s.empty:
            return "n=0"
        return (
            f"n={len(s)}, median={float(np.median(s)):.3f}, "
            f"p25={float(np.percentile(s, 25)):.3f}, "
            f"p75={float(np.percentile(s, 75)):.3f}, "
            f"min={float(s.min()):.3f}, max={float(s.max()):.3f}"
        )

    md = [
        "# Діагностика пропущених епізодів (OOF, v1-метрика)",
        "",
        "Конфіги: legacy θ=0.5 K=2 SQI=none; hysteresis θ_in=θ_out=0.5 K=2 R=0",
        "smooth=none SQI=none. Лише OOF. Джерело: `diag_missed_oof.csv`.",
        "",
        f"- Усього епізодів OOF: `{n_episodes}`",
        f"- Виявив legacy (v1): `{n_legacy_det}`",
        f"- Виявив hysteresis (v1): `{n_hyst_det}`",
        f"- Пропуски hysteresis серед виявлених legacy: **`{n}`**",
        f"- З них ACTIVE на першому вікні епізоду: **`{n_active}`** "
        f"({(100.0 * n_active / n) if n else 0:.1f}%)",
        f"- З `t_alert < t_ep_start` (той самий hop-сегмент): `{n_pre}`",
        f"- Розподіл `lead_sec` = t_ep_start − t_alert (лише pre-alert): {_dist(leads)}",
        f"- З `trigger_pos` перед епізодом: `{int(df['trigger_pos_before_episode'].sum()) if n else 0}`",
        f"- Розподіл lead від початку вікна-тригера (с): {_dist(leads_trig)}",
        "",
        "Примітка: `t_alert` = кінець 10 с вікна (`start/fs + 10`), а `t_ep_start` =",
        "початок першого аритмійного вікна. Тому `lead_sec` за `t_alert` часто",
        "від’ємний або порожній навіть коли тривога була на попередніх хопах;",
        "для інтерпретації «на скільки раніше почалась» див. також",
        "`lead_from_trigger_start_sec`.",
        "",
    ]
    md_path = OUT_DIR / "diag_missed_oof.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    logger.info("Wrote %s", md_path)


if __name__ == "__main__":
    main()
