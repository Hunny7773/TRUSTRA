# TRUSTRA — Zero-Cost Vercel + Neon Staging Architecture

## Overview

This staging setup keeps hosting cost at **$0/month** using only **Vercel Hobby** (`trustra-dashboard-staging`, `trustra-api-staging`) and **Neon Free PostgreSQL** (`trustra-staging`), without Vercel Pro, Railway, Render paid workers, Redis, or any continuously running container daemon.

```text
Browser ──► trustra-dashboard-staging (Vercel Vite SPA)
                    │  VITE_API_BASE_URL=https://trustra-api-staging.vercel.app
                    ▼
Telemetry ─► trustra-api-staging (Vercel FastAPI Python 3.14, ANALYSIS_MODE=request_triggered)
  Producer     1. Persist Event + EventAnalysisJob in PostgreSQL & COMMIT
  (POST /events) 2. Run bounded single-job AnalysisWorker.process_one(job.id)
               3. Write RiskAssessment + EventSequenceEvidence + Alert (if anomalous)
                    │  DATABASE_URL (Neon Pooled URI, sslmode=require)
                    ▼
             Neon Free PostgreSQL (trustra-staging, scale-to-zero after 5m idle)
```

---

## Neon Free-Tier Fit (Verified 2026 Limits)

- **Cost**: `$0/month` (no credit card required)
- **Compute allowance**: `100 CU-hours/month` (auto-suspends to zero after `5` minutes of inactivity; autoscaling up to `2` CU)
- **Storage**: `1 GB` PostgreSQL storage per project (`10` branches)
- **Egress**: `5 GB/month` public transfer
- **Why request-triggered mode preserves `$0` quota**: A continuous worker daemon polling every `1s` prevents Neon scale-to-zero and would burn `720+` hours/month. Request-triggered mode runs only during HTTP requests and allows Neon compute to suspend automatically when idle.

---

## Request-Triggered Analysis Architecture (`ANALYSIS_MODE=request_triggered`)

1. `POST /events` authenticates `X-TRUSTRA-Ingestion-Key`, validates/normalizes timestamps to UTC, enforces deduplication `(source, external_event_id)`, and inserts `Event` + `EventAnalysisJob` in **one committed PostgreSQL transaction**.
2. That insertion transaction is **closed before ML inference begins**.
3. If `ANALYSIS_MODE=request_triggered` and `job.status == "queued"` (user already has a mature baseline and timestamp is after baseline source end), FastAPI runs `run_bounded_jobs(...)` inside `src/worker/analysis_worker.py` for that single `job.id` (`INLINE_ANALYSIS_TIMEOUT_SECONDS=10`).
4. `AnalysisWorker.process_one(job_id)` atomically claims the row via `FOR UPDATE SKIP LOCKED`, opens a separate session for `analyze_stored_event()`, runs Random Forest + `RiskEngine` + `ScoreFusion` + informational `BehavioralSequenceEngine`, saves `RiskAssessment`, `EventSequenceEvidence`, and `Alert`, and marks `job.status = "completed"`.
5. **Cold-start protection**: Events for users without a mature baseline stay `pending_baseline`; historical events at/before baseline end become `excluded`. Inline processing never bypasses maturity rules.
6. **Admin recovery / retry (`POST /operations/analysis/retry`)**: Admin-only bounded batch endpoint (default `max_jobs=5`, capped by `ADMIN_RETRY_MAX_BATCH=10`) resets failed jobs and drains eligible queued jobs.

> **Important limitation**: Request-triggered serverless execution is designed for **low-volume personal/staging usage**, not sustained high-throughput ingestion. For 24/7 high-volume production throughput, switch `ANALYSIS_MODE=worker` and deploy `deployment/vercel-worker/Dockerfile` on a persistent container host.

---

## Database Unavailability & Authentication Guarantees

- **Startup / connection drops**: SQLAlchemy uses `pool_pre_ping=True`, `pool_recycle=300` (matching Neon's 5-minute idle suspend), and `connect_timeout=10`.
- **Friendly 503 handling**: Database `OperationalError` / `InterfaceError` / timeout exceptions return HTTP `503` with CORS headers intact and message:  
  `"TRUSTRA is temporarily unable to connect to its database. Please try again shortly."`
- **Permanent Admin Bootstrap**: `scripts/provision_admin.py` locks via PostgreSQL `pg_advisory_xact_lock`, verifies Alembic head `c7e2a8f41d09`, rejects bootstrap once any Admin exists, prompts twice with `getpass`, hashes with Argon2id, and records an `AuditLog` entry.
- **No public Admin registration**: Only existing Admins can create additional operator accounts via `POST /auth/accounts`.
