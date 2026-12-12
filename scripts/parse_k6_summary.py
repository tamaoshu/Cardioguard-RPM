"""Parse k6 --summary-export JSON into per-endpoint latency table."""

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
    for key, payload in metrics.items():
        if not key.startswith("http_req_duration"):
            continue
        # key like http_req_duration{name:patients_list}
        name = "http_req_duration"
        if "{name:" in key:
            name = key.split("{name:")[1].rstrip("}")
        row = row_from_http(name, payload)
        row["scenario"] = scenario
        avg = row["avg_ms"]
        p95 = row["p95_ms"]
        row["avg_le_p95"] = (
            avg is not None and p95 is not None and float(avg) <= float(p95) + 1e-9
        )
        rows.append(row)
    # custom soap trend
    if "soap_report_duration_ms" in metrics:
        row = row_from_http("soap_report_duration_ms", metrics["soap_report_duration_ms"])
        row["scenario"] = scenario
        avg = row["avg_ms"]
        p95 = row["p95_ms"]
        row["avg_le_p95"] = (
            avg is not None and p95 is not None and float(avg) <= float(p95) + 1e-9
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    frames = [
        extract(PERF / "k6_doctor_api_summary.json", "doctor_api"),
        extract(PERF / "k6_soap_report_summary.json", "soap_report"),
    ]
    auth_path = PERF / "k6_auth_login_summary.json"
    if auth_path.is_file():
        frames.append(extract(auth_path, "auth_login"))
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(PERF / "k6_latency_by_endpoint.csv", index=False)

    nfr_rows = table.loc[table["endpoint"].isin(
        ["patients_list", "patient_detail", "patient_alerts", "auth_login"]
    )].copy()
    lines = [
        "# k6 latency by endpoint (Session 5)",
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
    if not (table["avg_le_p95"].fillna(False).all()):
        lines.append("")
        lines.append("WARNING: some groups have avg > p95 (check export).")
    else:
        lines.append("")
        lines.append("All groups satisfy avg ≤ p95.")
    (PERF / "k6_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
