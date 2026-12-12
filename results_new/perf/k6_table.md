# k6 latency by endpoint (Session 5)

Per-tag stats from `--summary-export`. Avg must be ≤ p95 within one group.

               endpoint        avg_ms       med_ms       p90_ms        p95_ms p99_ms     min_ms      max_ms count    scenario  avg_le_p95
         patient_alerts     22.028982     14.43320     56.23020     69.402850   None     1.0207    438.1440  None  doctor_api        True
      http_req_duration     13.792685      9.68400     25.09925     44.139590   None     1.0207    953.4632  None  doctor_api        True
          patients_list      8.926448      8.40570     14.19260     17.702800   None     1.1396    227.8930  None  doctor_api        True
         patient_detail     10.192494      9.50800     16.65860     20.585800   None     1.5172    286.1109  None  doctor_api        True
      http_req_duration     13.792685      9.68400     25.09925     44.139590   None     1.0207    953.4632  None  doctor_api        True
      http_req_duration  27016.176240     21.60105 104726.33972 138639.280760   None     5.8025 172552.2218  None soap_report        True
      http_req_duration  27016.176240     21.60105 104726.33972 138639.280760   None     5.8025 172552.2218  None soap_report        True
soap_report_duration_ms 134871.500000 134871.50000 165016.70000 168784.850000   None 97190.0000 172553.0000  None soap_report        True
             auth_login    260.638291    260.75990    281.09989    286.342075   None   229.0239    290.2899  None  auth_login        True
      http_req_duration    260.638291    260.75990    281.09989    286.342075   None   229.0239    290.2899  None  auth_login        True
      http_req_duration    260.638291    260.75990    281.09989    286.342075   None   229.0239    290.2899  None  auth_login        True

## NFR2 (doctor p95 < 1000 ms @ ~50 VU)

- `patient_alerts`: p95=69.40285 ms → PASS
- `patients_list`: p95=17.7028 ms → PASS
- `patient_detail`: p95=20.5858 ms → PASS
- `auth_login`: p95=286.342075 ms → PASS

All groups satisfy avg ≤ p95.
