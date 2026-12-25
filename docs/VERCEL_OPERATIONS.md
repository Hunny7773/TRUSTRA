# TRUSTRA — Vercel Staging Operations & Incident Guide

## 1. Monitoring Without Inbound Worker HTTP
Vercel Daemons (and pull-based external worker containers) accept **no inbound HTTP or TCP traffic**. Monitor worker health via:
- `GET /operations/analysis` (requires Admin/Analyst/Viewer token): inspects `active_workers` (`AnalysisWorkerHeartbeat`), `jobs` counts (`pending_baseline`, `queued`, `processing`, `completed`, `failed`, `excluded`), `completed_latency_ms`, `connected_sources`, and `recent_failures`.
- Container `stdout`/`stderr` logs (`vercel logs` for API/Daemon or external provider logs).

## 2. Graceful Shutdown & Interruption Behavior
- `src/worker/analysis_worker.py` handles `SIGTERM` and `SIGINT` by setting `shutdown_requested = True`:
  1. Stops claiming new jobs immediately.
  2. Finishes any in-flight single-event `analyze_stored_event()` transaction if it completes within the platform grace period (Vercel default 30s).
  3. Marks its heartbeat row `status = "stopped"` and calls `engine.dispose()`.
  4. If hard-killed before finishing a claimed job, the job's `locked_at` expires after `LEASE_SECONDS = 300` and another worker instance safely reclaims it via `FOR UPDATE SKIP LOCKED` without duplicating `RiskAssessment` or `Alert` rows (idempotent `existing is not None` check + unique constraint on `risk_assessments.event_id`).

## 3. Recovering Queued or Failed Jobs (`ANALYSIS_MODE=request_triggered`)
- In zero-cost request-triggered mode, no persistent worker polls PostgreSQL in the background.
- When baseline enrollment releases previously `pending_baseline` jobs to `queued`, or when a transient error leaves a job `queued` or `failed`:
  1. Sign in as an **Admin**.
  2. Click **Process queued / retry failed** in Overview (`Analysis pipeline`), or call `POST /operations/analysis/retry` (`{"max_jobs": 5, "include_failed": true}`).
  3. Review results and `recent_failures` in `/operations/analysis` and `Audit activity` (`retry_analysis_jobs`).

## 4. Common Failure Diagnostics
- **Login or API returns HTTP 503 (`"TRUSTRA is temporarily unable to connect to its database. Please try again shortly."`)**: Verify `DATABASE_URL` and `DATABASE_SSLMODE=require` on `trustra-api-staging`, ensure Neon project is active, and inspect `vercel logs`.
- **`/health` returns `"status": "degraded"`**: Check `schema_ready` (run `alembic upgrade head` on staging Direct DSN) and `ingestion_ready` (set `INGESTION_API_KEY`).
- **CORS blocked in browser**: Ensure `CORS_ORIGINS` on `trustra-api-staging` matches the exact `https://<dashboard-domain>` origin (no trailing slash).
- **Worker `failed` jobs**: Inspect `recent_failures` in `/operations/analysis` or `Events` table `analysis_detail`.
- **Dashboard `VITE_API_BASE_URL` points to localhost**: Rebuild `trustra-dashboard-staging` with `VITE_API_BASE_URL=https://<staging-api-domain>` configured in Vercel Production environment variables.
