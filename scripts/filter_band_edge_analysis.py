"""Lean Session 8 filter diagnostics (no full retrain).

Measures R-peak amplitude after bandpass and filtfilt edge trim effects
(0 / 400 / N samples) on a few MIT-BIH records. Baseline band 0.5–8 Hz;
also reports 0.5–25 and 1–40 for amplitude comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dsp_filter import FS, ORDER, design_bandpass_sos
from preprocess_data import load_ecg_signal, resample_signal

BANDS = ((0.5, 8.0), (0.5, 25.0), (1.0, 40.0))
TRIMS = (0, 400)


def _r_amps(x: np.ndarray, fs: float = FS) -> np.ndarray:
    distance = max(1, int(0.33 * fs))
    peaks, _ = find_peaks(x, distance=distance, height=np.percentile(np.abs(x), 70) * 0.5)
    if peaks.size == 0:
        return np.asarray([], dtype=float)
    return np.abs(x[peaks])


def analyze_record(path: Path, record_id: int) -> dict:
    raw = load_ecg_signal(path)
    x = resample_signal(raw)
    out: dict = {"record_id": record_id, "n_samples": int(x.size), "bands": []}
    for f_low, f_high in BANDS:
        sos = design_bandpass_sos(FS, ORDER, f_low, f_high)
        from scipy.signal import sosfiltfilt

        y = sosfiltfilt(sos, x)
        band_row = {
            "f_low": f_low,
            "f_high": f_high,
            "trims": [],
        }
        for trim in TRIMS:
            if 2 * trim >= y.size:
                continue
            seg = y[trim : y.size - trim] if trim else y
            amps = _r_amps(seg)
            band_row["trims"].append(
                {
                    "trim_each_end": trim,
                    "n_peaks": int(amps.size),
                    "r_amp_mean": float(amps.mean()) if amps.size else None,
                    "r_amp_median": float(np.median(amps)) if amps.size else None,
                    "r_amp_p95": float(np.percentile(amps, 95)) if amps.size else None,
                }
            )
        # N = burn-in style: drop FS samples (1 s) each end
        n_trim = int(FS)
        if 2 * n_trim < y.size:
            seg = y[n_trim : y.size - n_trim]
            amps = _r_amps(seg)
            band_row["trims"].append(
                {
                    "trim_each_end": n_trim,
                    "label": "N_fs_1s",
                    "n_peaks": int(amps.size),
                    "r_amp_mean": float(amps.mean()) if amps.size else None,
                    "r_amp_median": float(np.median(amps)) if amps.size else None,
                    "r_amp_p95": float(np.percentile(amps, 95)) if amps.size else None,
                }
            )
        out["bands"].append(band_row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--records", type=int, nargs="+", default=[100, 105, 232])
    ap.add_argument("--out-dir", type=Path, default=Path("results_new/filter"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for rid in args.records:
        # MIT-BIH CSV naming used by project loaders
        candidates = list(args.raw_dir.rglob(f"*{rid}*.csv")) + list(
            args.raw_dir.rglob(f"{rid}.csv")
        )
        if not candidates:
            rows.append({"record_id": rid, "error": "file_not_found"})
            continue
        rows.append(analyze_record(candidates[0], rid))

    (args.out_dir / "r_amp_filtfilt_edges.json").write_text(
        json.dumps({"records": rows, "bands": BANDS, "trims": list(TRIMS) + ["N=fs"]}, indent=2),
        encoding="utf-8",
    )
    md = ["# Filter band R-amplitude & filtfilt edges (lean, no retrain)", ""]
    md.append("Bands: 0.5–8 (baseline), 0.5–25, 1–40 Hz. Trims: 0 / 400 / N=FS.")
    md.append("")
    for row in rows:
        if "error" in row:
            md.append(f"- record {row['record_id']}: {row['error']}")
            continue
        md.append(f"## Record {row['record_id']} (n={row['n_samples']})")
        for b in row["bands"]:
            md.append(f"- band {b['f_low']}–{b['f_high']} Hz:")
            for t in b["trims"]:
                md.append(
                    f"  - trim={t['trim_each_end']}: peaks={t['n_peaks']}, "
                    f"mean={t['r_amp_mean']}, median={t['r_amp_median']}, p95={t['r_amp_p95']}"
                )
        md.append("")
    md.append(
        "Full 3-seed NPZ rebuild + FINAL_CONFIG retrain for new bands: "
        "**budget-gated / not run** in this session (wall-clock after Stage 7)."
    )
    (args.out_dir / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
