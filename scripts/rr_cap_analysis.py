"""Quantify test windows where unconstrained peaks imply HR > 182 bpm."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai-dsp-service"))

from app.dsp_pipeline import (  # noqa: E402
    FS,
    MS_PER_SAMPLE,
    PEAK_DISTANCE,
    PEAK_HEIGHT,
    compute_cardio_metrics,
)

NPZ = ROOT / "data" / "processed" / "dataset_test_split_v2.npz"
OUT = ROOT / "results_new" / "perf" / "rr_cap_note.md"


def main() -> None:
    with np.load(NPZ, allow_pickle=False) as data:
        X = np.asarray(data["X"], dtype=np.float64)
        y = np.asarray(data["y"], dtype=np.int64)

    n = X.shape[0]
    capped_hr = np.zeros(n, dtype=np.float64)
    free_hr = np.zeros(n, dtype=np.float64)
    free_exceeds = np.zeros(n, dtype=bool)

    for i in range(n):
        w = X[i]
        capped = compute_cardio_metrics(w)
        capped_hr[i] = capped.heart_rate_bpm

        peaks, _ = find_peaks(w, distance=1, height=PEAK_HEIGHT)
        if peaks.size >= 2:
            rr = np.diff(peaks).astype(np.float64) * MS_PER_SAMPLE
            free_hr[i] = float(60000.0 / np.mean(rr))
            free_exceeds[i] = free_hr[i] > 182.0
        else:
            free_hr[i] = 0.0

    n_exceed = int(np.sum(free_exceeds))
    # Among windows where capped detector also reports HR>0
    capped_pos = capped_hr > 0
    note = f"""# Обмеження RR ≥ 330 мс (ЧСС ≤ ≈182 уд/хв)

## Код

`ai-dsp-service/app/dsp_pipeline.py`: `PEAK_DISTANCE = {PEAK_DISTANCE}` при
`FS = {FS}` Гц ⇒ мінімальний RR = {PEAK_DISTANCE * MS_PER_SAMPLE:.0f} мс ⇒
стеля ЧСС ≈ {60000.0 / (PEAK_DISTANCE * MS_PER_SAMPLE):.1f} уд/хв.
`height={PEAK_HEIGHT}`.

## Вимірювання на test split_v2

Файл: `{NPZ.as_posix()}` (n={n}).

| Показник | Значення |
|----------|---------:|
| Вікон з unconstrained HR > 182 | {n_exceed} ({100.0 * n_exceed / n:.2f}%) |
| Серед них y=Arrhythmia | {int(np.sum(free_exceeds & (y == 1)))} |
| Серед них y=Noise | {int(np.sum(free_exceeds & (y == 2)))} |
| Серед них y=Normal | {int(np.sum(free_exceeds & (y == 0)))} |
| Вікон з capped HR > 0 | {int(np.sum(capped_pos))} |
| Max free HR | {float(np.max(free_hr)):.1f} |
| Max capped HR | {float(np.max(capped_hr)):.1f} |

## Вплив на метрики класифікатора

HR / RR **не** є входом CNN/BiLSTM (вхід — вікно сигналу 10 с). Обмеження
впливає лише на відображувані HRV-метрики в телеметрії / SOAP, не на
Macro-F1 / recall моделі. Окреме перенавчання не потрібне.
"""
    OUT.write_text(note, encoding="utf-8")
    meta = {
        "n_windows": n,
        "n_free_hr_gt_182": n_exceed,
        "frac_free_hr_gt_182": n_exceed / n,
        "peak_distance": PEAK_DISTANCE,
        "rr_min_ms": PEAK_DISTANCE * MS_PER_SAMPLE,
        "hr_cap_bpm": 60000.0 / (PEAK_DISTANCE * MS_PER_SAMPLE),
    }
    (OUT.with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
