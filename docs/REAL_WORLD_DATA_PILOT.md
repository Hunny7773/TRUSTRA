# TRUSTRA — Real-World Telemetry Pilot, External Datasets & Labeling Procedure

## 1. Current Dataset Status
All datasets currently stored in `data/raw/`, `data/processed/`, and `data/experiments/v2_synthetic/` are **synthetic**. Synthetic benchmarks validate leakage prevention, feature parity, and sequence rules — they **do not** demonstrate real-world threat-detection accuracy.

## 2. Authorized Telemetry Sources
Collect only from explicitly authorized environments:
- **Windows Security Logs (4624 / 4625)**: `scripts/collect_windows_security.py` (requires elevated or Event Log Readers privileges).
- **Linux `auth.log` / `auditd`**: `src/ingestion/adapters/linux_auth.py`.
- **AWS CloudTrail**: `src/ingestion/adapters/aws_cloudtrail.py`.
- **Microsoft Entra ID Sign-In Logs**: `src/ingestion/adapters/entra_id.py`.

Never send private IPs or organizational identifiers to external GeoIP/enrichment services without explicit authorization. Record provenance and confidence when an authorized internal enrichment source is used.

## 3. External Public Dataset Suitability Assessment

### 3.1 Los Alamos National Laboratory (LANL) — Comprehensive Multi-Source Cyber-Security Events
- **Source / License**: LANL Advanced Research in Cyber Systems (ARCS); **CC0 (Public Domain)**; web registration required (cite Kent, 2015).
- **Scale**: 58 days, ~1.65B total events (~11–12 GB compressed / ~89 GB uncompressed); 12,425 users, 17,684 computers, 62,974 processes.
- **Core files**:
  - `auth.txt.gz` (~7.2 GB compressed, ~32 GB uncompressed, ~1.05B lines) — Windows/AD auth events (`time, src_user, dst_user, src_host, dst_host, auth_type, logon_type, orientation, success/failure`).
  - `redteam.txt.gz` (~4.8 KB compressed, 749 compromise rows) — `time,user@domain,src_host,dst_host`.
  - Supporting files: `proc.txt.gz` (~2.2 GB), `flows.txt.gz` (~1.1 GB), `dns.txt.gz` (~177 MB).
- **Compatibility & Gaps**: Maps cleanly to `user_external_id`, `device_id` (`src_host`), `host_id` (`dst_host`), `auth_method`, `success`, and relative `timestamp`. **Missing**: real calendar date/timezone, city/country geolocation, `session_id`, and resource sensitivity.
- **Label / Leakage Caution**: `redteam.txt` marks only known red-team lateral-movement events; unlabeled events may still contain unrecorded anomalies, and exact-timestamp matching against `redteam.txt` must exclude any red-team metadata from features.
- **Recommended Ingestion Strategy**: **Never load `auth.txt` into memory.** Use streaming line-by-line or day-partitioned DuckDB/CSV slicing to extract a reproducible bounded cohort (e.g., first 7–14 days for active red-team users + stratified normal control users) into a separate `data/external/lanl_sample/` path. No adapter is claimed implemented until written and tested.

### 3.2 CMU SEI CERT Insider Threat Test Dataset (r4.2 / r6.2)
- **Source / License**: CMU SEI / ExactData LLC (DARPA-sponsored); **CC BY 4.0**; DOI `10.1184/R1/12841247`.
- **Provenance Warning**: **CERT is synthetic**, not real enterprise telemetry. It can serve only as an *independent* synthetic benchmark (testing insider exfiltration/sabotage sequences across `logon.csv`, `device.csv`, `file.csv`, `email.csv`, `http.csv`, `psychometric.csv`, LDAP).
- **Suitability**: Useful only for secondary sequence-detection testing (`logon` + `device` + `file` correlation); does not replace authorized real-world enterprise logs.

## 4. Label Taxonomy vs. Alert Disposition (Strict Separation)
Never conflate an analyst alert disposition with a universal ground-truth event label:

| Category | Meaning | Baseline Enrollment Eligible? | Supervised ML Training Label? |
| --- | --- | --- | --- |
| `confirmed_normal` | Explicitly analyst-verified benign activity | **Yes** (subject to feature-specific policy) | Negative (`0`) |
| `suspicious` | Anomalous / policy-violating, unconfirmed | **No** (quarantine / exclude) | **Exclude** |
| `confirmed_malicious` | Verified incident / unauthorized access | **No** | Positive (`1`) |
| `unresolved` | Pending investigation or insufficient evidence | **No** | **Exclude** |
| `alert_false_positive` (disposition) | Alert adjudicated benign at incident level | **No** automatically — individual underlying events still require explicit `confirmed_normal` review | Track separately for threshold calibration |

## 5. Feature-Specific Baseline Eligibility Policy
Different behavioral statistics need different eligibility rules instead of one blanket `label == 0 and success == True`:
- **Known devices / locations**: `confirmed_normal` events with non-missing `device_id` / `location` (typically successful auth/operations).
- **Failed-login baseline rate**: `confirmed_normal` login events *including* analyst-confirmed benign typos/password failures — otherwise baseline `average_failed_login_ratio` is artificially forced to `0.0`.
- **Working-hour baseline**: `confirmed_normal` events regardless of operation outcome, converted via trusted user IANA timezone.
- **Session history**: Only events carrying verified source-supplied `session_id` with matching session creation/termination.

## 6. Baseline Poisoning Safeguards & Pilot Gate
- Preserve immutable `BehaviorBaselineVersion` snapshots and `source_event_ids`.
- Reject `suspicious`, `unresolved`, and `confirmed_malicious` events from baseline enrollment.
- Require explicit human analyst approval (`reviewed_as_normal=True` + audit log) — never auto-promote post-alert events or drift-triggered batches.
- **Pilot Phases**: Weeks 1–3 Enrollment → Weeks 4–6 Shadow Mode → Track A (chronological) + Track B (unseen-user) + Alert-Budget evaluation gate before promoting any candidate model.
