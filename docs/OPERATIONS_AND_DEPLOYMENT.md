# TRUSTRA Operations, Deployment & Recovery Runbook

## 1. Database Backup and Restoration Verification

### Creating a Backup (`trustra`)
Use `scripts/backup_database.py` to create a custom-format `pg_dump` archive and verify its table of contents via `pg_restore --list`:

```powershell
.\.venv\Scripts\python.exe scripts\backup_database.py --output "$env:USERPROFILE\Documents\TRUSTRA-backups\trustra-pre-migration-$(Get-Date -Format 'yyyyMMdd-HHmmss').dump"
```

### Independent Restoration Test (`trustra_test` only)
Never restore into `trustra` during a drill. Verify archive restorability against `trustra_test`:

```powershell
$env:PGPASSWORD = "<db_password>"
pg_restore --host=localhost --port=5432 --username=trustra_app --dbname=trustra_test --clean --if-exists "$env:USERPROFILE\Documents\TRUSTRA-backups\<archive>.dump"
```

## 2. Application Database Migration Status & Audit (`trustra`)

- **`trustra` current revision**: `d15a6b4c92e1` (1 active Admin account verified; untouched).
- **`trustra_test` current revision & Alembic head**: `c7e2a8f41d09`.

### Intervening Migrations (`d15a6b4c92e1` → `c7e2a8f41d09`)
1. **`f4b91d8e2c77`** (*Add durable event analysis jobs and worker heartbeats*):
   - **Tables/Indexes**: Creates `event_analysis_jobs` (FK `events.id` ON DELETE CASCADE, unique `event_id`, `ix_event_analysis_jobs_ready`) and `analysis_worker_heartbeats` (`ix_analysis_worker_heartbeats_last_seen`).
   - **Locks / Data loss**: Minimal lock on `events` during FK validation; no data modified; downgrade drops both new tables (loses job/heartbeat history if rolled back).
2. **`e83c0d91a642`** (*Record the loaded model artifact fingerprint on assessments*):
   - **Columns**: Adds nullable `model_fingerprint` (`VARCHAR(64)`) to `risk_assessments` (idempotent inspection check).
   - **Locks / Data loss**: Metadata-only `ACCESS EXCLUSIVE` brief lock in PostgreSQL (no backfill); downgrade drops `model_fingerprint`.
3. **`9f3a6c2d8b41`** (*Add baseline waiting and operator-facing job reasons*):
   - **Columns / Backfill**: Adds nullable `status_reason` (`VARCHAR(500)`) to `event_analysis_jobs`; updates `status = 'queued' WHERE status = 'pending'`.
   - **Downgrade risk**: Maps `queued → pending` and collapses `pending_baseline` / `excluded` jobs into `failed` (state loss on rollback).
4. **`b4e7c1a9d602`** (*Use queued as the database default for analysis jobs*):
   - **Constraints/Defaults**: Alters `event_analysis_jobs.status` server default to `'queued'` (reversible to `'pending'`).
5. **`c7e2a8f41d09`** (*Add informational event sequence evidence table*):
   - **Tables/Indexes**: Creates `event_sequence_evidences` (FKs to `risk_assessments.id`, `events.id`, `users.id` ON DELETE CASCADE; unique constraints on `assessment_id` and `event_id`; indexes `ix_event_sequence_evidences_user_created` and `ix_event_sequence_evidences_event_id`).
   - **Compatibility**: `analysis_service.py` checks table existence via `has_sequence_evidence_table(db)` so unmigrated `trustra` schemas remain error-free until approved; downgrade drops the table cleanly.

**Approved Migration Procedure (requires explicit operator approval before running against `trustra`):**
1. Stop running `trustra` API and worker processes.
2. Create and verify a fresh backup via `scripts/backup_database.py` and test restore into `trustra_test`.
3. Confirm `.env` targets `DATABASE_NAME=trustra` and run:
   ```powershell
   .\.venv\Scripts\python.exe -m alembic upgrade head
   ```
4. Verify `GET /health` returns `"schema_ready": true` and `"migration_revision": "c7e2a8f41d09"`.

## 3. `INGESTION_API_KEY` Configuration, Rotation & Monitoring

`INGESTION_API_KEY` is currently unset in `.env`, causing `POST /events` to fail closed and `GET /health` to report `"status": "degraded"`, `"ingestion_ready": false`. Never weaken this check.

- **Key generation** (run locally, never commit or log output):
  ```powershell
  .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
  ```
- **Local `.env` configuration**: Set `INGESTION_API_KEY=<generated-secret>` (and `TRUSTRA_LOCAL_INGESTION_API_KEY` for Docker test Compose).
- **Producer-side configuration**: Set `INGESTION_API_KEY` and `TRUSTRA_API_URL` in the collector process environment (e.g., Windows Task Scheduler / Linux systemd `EnvironmentFile` with `0600` permissions).
- **Rotation procedure**: Coordinate producer restart with API reload/restart using a new `secrets.token_urlsafe(32)` key; revoke old key immediately after collector confirms `201` ingestion.
- **Auth-failure monitoring**: Monitor HTTP `401`/`403` spikes on `POST /events` at the reverse proxy and review `AuditLog` entries via `/audit`.

## 4. Docker (Test-Only) & Windows Collector Notes

- **Docker Compose (`compose.yaml`)**: Explicitly targets `trustra_test` (port `5433`). Do **not** point `compose.yaml` at `trustra`. When Docker Desktop is running (`docker info` succeeds), validate test-only Compose via:
  ```powershell
  docker compose config
  docker compose up --build -d
  ```
  Never delete Docker volumes, WSL distributions, or virtual disks if `//./pipe/docker_engine` is unavailable.
- **Windows Security Collector (`scripts/collect_windows_security.py`)**: Live reading of the `Security` event log requires an account in the `Event Log Readers` local group or elevated privileges (`SeSecurityPrivilege`). Non-elevated runs fail with `UnauthorizedAccessException`. Verify normalization & checkpoint logic offline with `pytest tests/test_windows_security_collector.py`.

## 5. Dashboard Visual Verification Checklist
When Chrome remote debugging is enabled (`chrome://inspect/#remote-debugging`), verify login and authenticated workflows across:
- `1440 × 900` (desktop wide)
- `1366 × 768` (standard laptop)
- `768 × 1024` (tablet portrait)
- `390 × 844` (mobile)
