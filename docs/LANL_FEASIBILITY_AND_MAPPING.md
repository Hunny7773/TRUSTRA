# TRUSTRA — LANL Authentication Feasibility & Mapping Study

## 1. Source Overview & Constraints
- **Dataset**: Los Alamos National Laboratory (LANL) *Comprehensive, Multi-Source Cyber-Security Events* (Kent, 2015; CC0 Public Domain; ~1.65B events over 58 days; ~11–12 GB compressed / ~89 GB uncompressed).
- **Authentication scope (`auth.txt.gz`)**: ~7.2 GB compressed (~32 GB uncompressed, ~1.05B lines) covering Windows/AD authentication across 12,425 de-identified users and 17,684 computers.
- **Red-team ground truth (`redteam.txt.gz`)**: ~749 compromise rows (`time,user@domain,src_host,dst_host`).
- **Critical constraints**:
  1. **Never load `auth.txt` into memory** or ingest into production `trustra` DB.
  2. **Label uncertainty**: `redteam.txt` records only known red-team lateral-movement events; unlabeled events are **not** guaranteed confirmed benign.
  3. **Failed-authentication handling**: `auth.txt` contains `Success`/`Fail` outcomes; any baseline evaluation must enforce feature-specific baseline eligibility (confirmed benign failed logins stay separate from trusted successful device lists).

## 2. Field Mapping & Gaps

| LANL `auth.txt` Field | TRUSTRA Event Field | Preservation / Gap |
| --- | --- | --- |
| `time` (integer epoch second ≥ 1) | `timestamp` | Relative offset only (anchor e.g. `2026-01-01T00:00:00Z + time` for ordering; mark calendar/timezone unknown). |
| `src_user@domain` | `user_external_id` | De-identified token (e.g., `U12@DOM1`); isolate from system accounts (`SYSTEM$`). |
| `src_computer` | `device_id` | Preserved as de-identified host token (`C1`). |
| `dst_computer` | `payload.dst_host` | Preserved in `payload` for lateral-movement / destination-fanout context. |
| `auth_type` / `logon_type` | `payload.auth_method` / `payload.logon_type` | Preserved in `payload`; enables `SEQ_AUTH_METHOD_CHANGE` evaluation. |
| `auth_orientation` | `payload.auth_orientation` | Distinguishes `LogOn`, `LogOff`, `TGS`, `TGT`. |
| `success/failure` | `success` | Exact boolean (`Success` → `True`, `Fail` → `False`). |
| Line index + file hash | `external_event_id` | Deterministic `lanl:auth:<line_no>` preserving exact source record identity. |
| *(absent)* | `city`, `country`, `session_id`, `timezone` | Explicitly `None` / absent — never fabricated. |

## 3. Recommended Streaming Evaluation Protocol (Future Partitioned Experiment)
1. Stream `auth.txt.gz` line-by-line (or via DuckDB partitioned Parquet chunks) selecting a bounded cohort (e.g., users appearing in `redteam.txt` + matched control users over a 14–21 day slice).
2. Store extracted sample solely under `data/external/lanl_sample/` (never in `data/raw/`, `data/processed/`, or `trustra` DB).
3. Match `redteam.txt` strictly by `(time, user, src_host, dst_host)` as `redteam_compromise = True` while explicitly flagging non-matching events as `unlabeled_background` (not proven benign).
4. Evaluate **Unseen-User** and **Known-User-Temporal** splits separately from synthetic benchmarks.
