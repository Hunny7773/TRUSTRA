# TRUSTRA — OCSF v1.10.0 & MITRE ATT&CK v20.2 Mapping

> Verified against official releases as of December 2026: **OCSF v1.10.0** (released November 20, 2026) and **MITRE ATT&CK v20.2** (December 2026 agile update; v20 released October 13, 2026).

## 1. OCSF v1.10.0 Compatibility & Python 3.14 Note

- **Pinned reference**: OCSF `v1.10.0` (do not follow mutable `main` schema branches).
- **Runtime dependency note (`ocsf-lib`)**: Official `ocsf-lib-py` targets Python `^3.11` and upstream guidance warns against Python `3.14` compatibility gaps. Because TRUSTRA runs on Python `3.14.7`, TRUSTRA uses lightweight explicit schema mapping and validation rather than adding `ocsf-lib` as a runtime dependency.

| TRUSTRA Concept | OCSF v1.10.0 Mapping | Interoperability Status | Notes / Gap |
| --- | --- | --- | --- |
| Authentication (`login` / `logout`) | Class `3002` (`activity_id=1` Logon, `2` Logoff) | **Supported** | Mapped in `linux_auth`, `entra_id`, `aws_cloudtrail`, `windows_security`. |
| API / User Activity | Class `6003` (API Activity) | **Supported** | Mapped in `aws_cloudtrail`; other user actions map via `event_type`. |
| Session Context (`payload.session_id`) | `session.uid` | **Partially supported** | Optional only; never invented when absent. |
| Identity Management | `user.uid`, `user.name`, `account_change` / `privilege_escalation` | **Supported** | `user_external_id` maps identity; `payload` carries source attributes. |
| Network Activity (`ip_address`) | `src_endpoint.ip` | **Partially supported** | Source IP captured; destination IP/port and network-flow classes (`4001`) absent. |
| Process Activity | Process / `exe` (`linux_auditd` `payload.exe`) | **Unsupported (core schema)** | Only optional JSON `payload` metadata; no dedicated Class `1007` Process Activity pipeline. |
| Event Correlation (`external_event_id`) | `metadata.uid` + `correlating_event_ids` | **Supported** | Deduplicated on `(source, external_event_id)`. |
| Source Metadata (`source`, `payload`) | `metadata.product`, `metadata.version` | **Supported** | Preserved per adapter without breaking schema changes. |

## 2. MITRE ATT&CK v20.2 Detection Strategy Mapping

Tags attach **only** to implemented rules in [sequence_engine.py](file:///c:/Users/Jayvardhan/Desktop/Projects/trustra/src/detection/sequence_engine.py).

| Strategy | Official Name (v20.2) | Technique | Coverage Status | Implemented Rules & Telemetry Requirement |
| --- | --- | --- | --- | --- |
| **DET0079** | Remote Service Session Hijacking | T1563 | **Unsupported without `session_id` / Partially supported with `session_id`** | `SEQ_SESSION_USER_MISMATCH`, `SEQ_SESSION_DEVICE_MISMATCH`, `SEQ_ACTIVITY_AFTER_LOGOUT`, `SEQ_ORPHAN_LOGOUT_NOVEL_CONTEXT`. Skip cleanly when `session_id` is absent; lacks PTY/RDP process telemetry. |
| **DET0096** | Account Manipulation Behavior Chain Detection | T1098 | **Partially supported** | `SEQ_PRIV_CHANGE_THEN_ACCESS` correlates `password_change` / `privilege_escalation` / `account_change` → resource access within 60m. Lacks command-line/process-lineage analytics. |
| **DET0560** | Valid Account Abuse Across Platforms | T1078 | **Partially supported** | `SEQ_AUTH_FAIL_THEN_SUCCESS`, `SEQ_AUTH_METHOD_CHANGE` (needs `auth_method`), `SEQ_CONCURRENT_LOCATIONS` (needs non-missing `location`), `SEQ_NOVEL_DEVICE_AND_LOCATION` (needs confirmed baseline + device/location). |
