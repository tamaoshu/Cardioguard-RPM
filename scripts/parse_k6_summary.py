from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PERF = Path("results_new/perf")


def metrics_for(summary: dict, metric: str) -> dict:
    return summary.get("metrics", {}).get(metric, {})


def row_from_http(name: str, values: dict) -> dict:
    # k6 summary-export may nest under "values" or flatten at top level.
    v = values.get("values", values) if isinstance(values, dict) else {}
    return {
        "endpoint": name,
        "avg_ms": v.get("avg"),
        "med_ms": v.get("med"),
        "p90_ms": v.get("p(90)"),
        "p95_ms": v.get("p(95)"),
        "p99_ms": v.get("p(99)"),
        "min_ms": v.get("min"),
        "max_ms": v.get("max"),
        "count": v.get("count"),
    }


def extract(path: Path, scenario: str) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    metrics = data.get("metrics", {})
    http_fail_val = metrics.get("http_req_failed", {})
    http_fail_rate = (http_fail_val.get("values", http_fail_val) or {}).get("value")
    for key, payload in metrics.items():
        if key.startswith("http_req_duration"):
            name = "http_req_duration"
            if "{name:" in key:
                name = key.split("{name:")[1].rstrip("}")
            row = row_from_http(name, payload)
        elif key in ("soap_report_duration_ms", "stomp_connect_ms", "stomp_first_telemetry_ms"):
            row = row_from_http(key, payload)
        else:
            continue
        row["scenario"] = scenario
        row["http_req_failed_rate"] = http_fail_rate
        avg = row["avg_ms"]
        p95 = row["p95_ms"]
        row["avg_le_p95"] = (
            avg is not None and p95 is not None and float(avg) <= float(p95) + 1e-9
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=PERF)
    parser.add_argument("--out-dir", type=Path, default=PERF)
    args = parser.parse_args()
    in_dir = args.in_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("k6_smoke_summary.json", "smoke"),
        ("k6_doctor_api_summary.json", "doctor_api"),
        ("k6_live_monitoring_summary.json", "live_monitoring"),
        ("k6_soap_report_summary.json", "soap_report"),
        ("k6_auth_login_summary.json", "auth_login"),
    ]
    frames = []
    skipped: list[str] = []
    for filename, scenario in candidates:
        p = in_dir / filename
        if p.is_file():
            df = extract(p, scenario)
            if not df.empty:
                frames.append(df)
        else:
            skipped.append(f"{scenario} ({filename} missing)")
    if not frames:
        raise FileNotFoundError(f"No k6 summary JSON files found in {in_dir}")
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(out_dir / "k6_latency_by_endpoint.csv", index=False)

    nfr_rows = table.loc[table["endpoint"].isin(
        ["patients_list", "patient_detail", "patient_alerts", "auth_login"]
    )].copy()
    lines = [
        "# k6 latency by endpoint",
        "",
        "Per-tag stats from `--summary-export`. Avg must be ≤ p95 within one group.",
        "",
        table.to_string(index=False),
        "",
        "## NFR2 (doctor p95 < 1000 ms @ ~50 VU)",
        "",
    ]
    for _, r in nfr_rows.iterrows():
        p95 = r["p95_ms"]
        ok = p95 is not None and float(p95) < 1000.0
        lines.append(
            f"- `{r['endpoint']}`: p95={p95} ms → {'PASS' if ok else 'FAIL'}"
        )
    if skipped:
        lines.extend(["", "## Skipped scenarios", "", *[f"- {s}" for s in skipped]])
    if not (table["avg_le_p95"].fillna(False).all()):
        lines.append("")
        lines.append("WARNING: some groups have avg > p95 (check export).")
    else:
        lines.append("")
        lines.append("All groups satisfy avg ≤ p95.")
    (out_dir / "k6_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
