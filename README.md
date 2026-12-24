# TRUSTRA

TRUSTRA is a local behavioral risk prototype. It stores users and events in PostgreSQL, scores events with the checked-in hybrid ML artifact, stores each assessment once, creates alerts for anomalous results, and provides a small review dashboard.

## Requirements

- Python 3.14
- Node.js 20.19+ or 22.12+
- PostgreSQL reachable at `localhost:5432`

The API uses PostgreSQL credentials configured in `.env`; do not commit that file. Expected keys are `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_NAME`, `DATABASE_USER`, and `DATABASE_PASSWORD`. Monitored identities are stored in `users`; analyst identities are stored separately in `user_accounts`.

## First-time setup

From the repository root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create the configured PostgreSQL role/database if needed. Before migrating an existing application database, select it explicitly and create a new custom-format backup outside the repository. The backup helper refuses to run unless the selected database is exactly `trustra`, never overwrites an existing file, and verifies the archive with `pg_restore --list`:

```powershell
$env:DATABASE_NAME = "trustra"
$backupPath = Join-Path $env:USERPROFILE "Documents\TRUSTRA-backups\trustra-before-d15a6b4c92e1.dump"
.\.venv\Scripts\python.exe scripts\backup_database.py --output $backupPath
```

After reviewing the verified backup and approving the application database migration, apply the pending revision:

```powershell
$env:DATABASE_NAME = "trustra"
python -m alembic upgrade head
```

Configure a private `INGESTION_API_KEY` in the API environment before accepting telemetry. Producers send it as `X-TRUSTRA-Ingestion-Key`; the API fails closed when it is missing. Do not put the key in source control or print it in logs.

Set `CORS_ORIGINS` to a comma-separated allowlist of dashboard origins when the dashboard and API are served from different origins. Local defaults cover Vite ports 5173 through 5175; production deployments should list only their trusted dashboard origin.

Provision the first administrator explicitly after the database is at migration head. The script confirms the configured database and reads the password without echoing it:

```powershell
.\.venv\Scripts\python.exe scripts\provision_admin.py admin@example.com
```

Existing accounts are never promoted by default. `--promote-existing` requires a separate typed confirmation before changing role, status, password, and active sessions. Administrators can provision, list, update, and revoke sessions for analyst accounts through `/auth/accounts`; Admins and Analysts can browse `/audit`. Dashboard operations require sign-in; health and model status are read-only public endpoints. Analysts can investigate events and review alerts and baselines; viewers have read access; administrators manage monitored identities and analyst access.

Install dashboard packages:

```powershell
cd apps\dashboard
npm.cmd ci
cd ..\..
```

## Isolated Docker development stack

The Compose stack uses a container-local PostgreSQL database named `trustra_test`, binds PostgreSQL to `127.0.0.1:5433`, and never uses the workstation database at `localhost:5432`. Set distinct local-only values for `TRUSTRA_LOCAL_DB_PASSWORD` and `TRUSTRA_LOCAL_INGESTION_API_KEY` in the private `.env` file before starting it. The migration service applies repository migrations only to this isolated test database; API readiness waits for that service and the model health check.

```powershell
docker compose up --build
```

The PostgreSQL data volume is retained when containers stop. Do not add `-v` to `docker compose down` if you need to preserve the local test database.

## Run locally

Terminal 1, from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn apps.api.main:app --reload
```

Terminal 2, from the repository root:

```powershell
cd apps\dashboard
npm.cmd run dev
```

Open `http://localhost:5173/`. The API health endpoint is `http://127.0.0.1:8000/health`; interactive API docs are at `http://127.0.0.1:8000/docs`.

## Demo flow

With the API running, execute from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\demo_flow.py
```

The script uses the artifact's `user_001` baseline, labels a newly created account `TRUSTRA Demo`, creates demo-tagged events, scores the latest event, and acknowledges/resolves the resulting alert. It never deletes data and refuses to reuse `user_001` if it exists with a different name. If it reports that the model found no anomaly, no alert will be available to resolve for that run.

## Tests and frontend checks

Tests are forced onto a separate database named `trustra_test`; a runtime guard aborts if test mode resolves to another database. Create that database first, then migrate only it:

```powershell
$env:DATABASE_NAME = "trustra_test"
$env:ENVIRONMENT = "test"
$env:DATABASE_PORT = "5432"
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m pytest -v -x -o faulthandler_timeout=60
```

These test commands do not target or reset the `trustra` database. Frontend checks:

```powershell
cd apps\dashboard
npm.cmd run lint
npm.cmd run build
```

## Train and evaluate the hybrid model

From the repository root, the trainer uses only the frozen train and validation splits and refuses to overwrite an existing artifact unless `--overwrite` is explicit. Use a separate output path to review a candidate:

```powershell
cd C:\Users\Jayvardhan\Desktop\Projects\trustra
.\.venv\Scripts\python.exe scripts\train_hybrid_model.py --output artifacts\trustra_model-candidate.joblib
```

Evaluate the train/validation-selected configuration on the untouched chronological test split:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_hybrid_risk.py
```

The test split is used only for the final report, never for model or threshold selection. Compare candidate test metrics with the current artifact before replacing it.

## API workflow

1. `POST /users` registers an account.
2. `POST /events` stores an event and a pending analysis job atomically when the producer supplies `X-TRUSTRA-Ingestion-Key`.
3. The background worker analyzes queued events after they are ingested. `POST /events/{event_id}/analyze` remains available for an authenticated synchronous retry/investigation and returns the saved assessment on repeat calls.
4. `GET /alerts` lists alerts; `PATCH /alerts/{id}` accepts `{"status":"acknowledged"}` or `{"status":"resolved"}`.

Stored-event scoring requires a mature PostgreSQL behavioral baseline; synthetic training profiles bundled in the artifact are never treated as production enrollment. Authorized Analysts or Admins inspect the selected events, explicitly confirm them as normal or benign, provide an enrollment reason, and approve enrollment with `POST /users/{id}/baseline/enroll`. The actor, reason, confirmation, baseline version, and source event IDs are recorded. Failed or assessed-anomalous events are rejected. At least 20 confirmed successful events are needed for maturity by default; this threshold is configurable with `BASELINE_MIN_EVENTS`.

New jobs wait in `pending_baseline` while a user has no mature confirmed profile. When an analyst approves a mature baseline, release is part of the same database transaction: source events and events at or before the latest baseline source timestamp become `excluded`; only later events become `queued`. An immature baseline keeps jobs waiting without worker retries. `GET /events` exposes each job's state and reason, and `GET /operations/analysis` shows waiting, queued, processing, failed, and excluded counts. Baseline snapshots and source event IDs are preserved in `behavior_baseline_versions`; `GET /users/{id}/baseline/versions` lists them. Drift is reported for analyst review and does not automatically alter alert decisions.

`GET /auth/accounts` lists accounts for Admins; `PATCH /auth/accounts/{id}` changes role or status without allowing the final active Admin to be removed. `GET /auth/accounts/{id}/sessions` returns session metadata without bearer credentials, and `POST /auth/accounts/{id}/sessions/revoke` revokes active sessions. `GET /audit` is paginated and available to Admins and Analysts. Account, session, user, alert, baseline, and assessment changes are attributed in the audit log.

## Automatic analysis worker

Every successfully ingested event and its `event_analysis_jobs` row are committed in the same PostgreSQL transaction. Run one worker process from the repository root:

```powershell
.\.venv\Scripts\python.exe -m src.worker.analysis_worker
```

The worker claims queued jobs with PostgreSQL `FOR UPDATE SKIP LOCKED`, records a heartbeat, retries unexpected processing failures with bounded backoff, and recovers jobs whose worker lease expired. Genuine processing failures become `failed`; invalid or pre-baseline events become `excluded`; missing or immature baselines remain in `pending_baseline`. The existing analyst endpoint remains available and uses the same repeat-safe analysis service. `GET /operations/analysis` reports each queue state, active worker heartbeats, last successful ingestion, and latency over the latest completed jobs. The dashboard refreshes operational data and alerts every 15 seconds; this is polling, not push delivery.

## Windows Security logon producer

`scripts/collect_windows_security.py` reads Windows Security event IDs 4624 and 4625, maps account names to existing monitored identities, and posts normalized login events. It requires permission to read the Security log, an explicit JSON identity map, and `INGESTION_API_KEY` in the process environment. It never creates monitored identities. A local checkpoint is stored under the user profile by default; duplicate event IDs are safe to resend.

Example identity map (replace with real organization mappings in a private file):

```json
{
  "ACME\\jane.doe": "employee-1042"
}
```

Run it from PowerShell on the Windows host:

```powershell
.\.venv\Scripts\python.exe scripts\collect_windows_security.py --identity-map $env:USERPROFILE\TRUSTRA\windows-identities.json
```

The collector has unit tests for normalization and mapping. Live Security-log access, Windows permissions, Task Scheduler operation, and delivery into a running TRUSTRA deployment still require host-side verification. Only login success/failure is currently mapped; other Windows event families are not collected.

## Model artifact delivery

Model artifacts stay outside Git. Clean Docker builds include an empty `artifacts/` directory marker, while the API and worker read the artifact from the mounted model directory. Set `TRUSTRA_MODEL_DIR` to a controlled directory containing the trusted `trustra_model.joblib` before running Compose. `MODEL_ARTIFACT_PATH` can select a different artifact path for direct API or worker startup. Do not replace the active artifact in place without evaluating and reviewing a separate candidate.
