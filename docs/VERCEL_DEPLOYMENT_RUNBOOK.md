# TRUSTRA — Vercel Staging Deployment Runbook

> **Pre-condition**: Local `trustra` (`d15a6b4c92e1`) and `trustra_test` (`c7e2a8f41d09`) must NEVER be referenced or migrated during staging setup.

## Phase 1 — Create Staging PostgreSQL & Apply Migrations
1. Provision an empty hosted PostgreSQL database (recommended: **Neon** in `ap-southeast-1` Singapore via Vercel Marketplace or Neon Console).
2. Obtain BOTH the **Direct** connection string (`DIRECT_DATABASE_URL` for migrations & worker) and **Pooled** connection string (`POOLED_DATABASE_URL` for Vercel API functions).
3. Verify Alembic head locally (`c7e2a8f41d09`) and apply migrations explicitly against the staging **Direct** DSN:
   ```powershell
   $env:ENVIRONMENT = "staging"
   $env:DATABASE_URL = "<STAGING_DIRECT_DATABASE_URL>"
   $env:DATABASE_SSLMODE = "require"
   .\.venv\Scripts\python.exe -m alembic current
   .\.venv\Scripts\python.exe -m alembic upgrade head
   ```
4. Verify tables exist (`users`, `events`, `risk_assessments`, `risk_factors`, `alerts`, `behavior_baselines`, `behavior_baseline_versions`, `event_analysis_jobs`, `analysis_worker_heartbeats`, `event_sequence_evidences`, `user_accounts`, `analyst_sessions`, `audit_logs`).

## Phase 2 — Provision Initial Staging Admin
Run the existing provisioning script **against the staging Direct DSN** (never copy local Admin hashes):
```powershell
$env:ENVIRONMENT = "staging"
$env:DATABASE_URL = "<STAGING_DIRECT_DATABASE_URL>"
.\.venv\Scripts\python.exe scripts\provision_admin.py
```

## Phase 3 — Deploy Project B: `trustra-api-staging` (Repository Root)
1. Link repository root (do not commit `.vercel/`):
   ```powershell
   vercel link --project trustra-api-staging
   ```
   Ensure Vercel project settings have Root Directory = `.` (repository root) and Build/Framework = Python (using `pyproject.toml` `[tool.vercel] entrypoint = "apps.api.main:app"`, `.python-version` `3.14`, `vercel.json`, and `.vercelignore`).
2. Generate staging ingestion secret locally (never commit or paste into docs):
   ```powershell
   .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
3. Set Production environment variables on `trustra-api-staging` (`vercel env add <NAME> production`):
   - `ENVIRONMENT=staging`
   - `DATABASE_URL=<STAGING_POOLED_DATABASE_URL>`
   - `DATABASE_SSLMODE=require`
   - `INGESTION_API_KEY=<GENERATED_STAGING_KEY>`
   - `CORS_ORIGINS=https://<staging-dashboard-domain>`
   - `MODEL_ARTIFACT_PATH=./artifacts/trustra_model.joblib`
4. Deploy:
   ```powershell
   vercel deploy --prod
   ```
5. Verify Linux target runtime health & model load:
   - `GET https://<staging-api-domain>/health` → `"status": "ok"`, `"model_loaded": true`, `"schema_ready": true`, `"migration_revision": "c7e2a8f41d09"`, `"ingestion_ready": true`.
   - `GET https://<staging-api-domain>/model` → `"artifact_fingerprint": "ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546"`.

## Phase 4 — Deploy Project A: `trustra-dashboard-staging` (`apps/dashboard`)
1. From `apps/dashboard`, link as a separate Vercel project (`root = apps/dashboard`):
   ```powershell
   cd apps\dashboard
   vercel link --project trustra-dashboard-staging
   vercel env add VITE_API_BASE_URL production   # value: https://<staging-api-domain>
   vercel deploy --prod
   ```
2. Update `CORS_ORIGINS` on `trustra-api-staging` if the exact dashboard domain changed, and redeploy API.

## Phase 5 — Deploy Background Worker (`deployment/vercel-worker/Dockerfile`)
- **Option A (External Container Worker — Fly.io / Railway / Render / Cloud Run, recommended on Vercel Hobby)**:
  1. Build from repository root: `docker build --platform linux/amd64 -f deployment/vercel-worker/Dockerfile -t trustra-worker:staging .`
  2. Verify Linux runtime & model inside container before starting daemon: `docker run --rm trustra-worker:staging python scripts/verify_runtime_smoke.py` (or copy `scripts/verify_runtime_smoke.py` temporarily; note `Dockerfile` already asserts `trustra_model.joblib` SHA-256 `ebe4cbf...` at build time).
  3. Run container with `ENVIRONMENT=staging`, `DATABASE_URL=<STAGING_DIRECT_DATABASE_URL>`, `DATABASE_SSLMODE=require`, `MODEL_ARTIFACT_PATH=/app/artifacts/trustra_model.joblib`.
- **Option B (Vercel Daemon — requires Vercel Pro upgrade & explicit approval)**:
  Copy `deployment/vercel-worker/vercel.daemon.example.json` to `vercel.json` on `trustra-api-staging` and `vercel deploy --prod`.

## Phase 6 — End-to-End Synthetic Staging Smoke Test
1. Sign in to `https://<staging-dashboard-domain>` using the staging Admin account.
2. Create synthetic user `staging-test-001`.
3. Send 20 synthetic normal login events to `POST https://<staging-api-domain>/events` with `X-TRUSTRA-Ingestion-Key` → verify `201`, `analysis_status: "pending_baseline"`, duplicate resend returns `409`, invalid key returns `401`.
4. Enroll baseline in Dashboard (`Baselines` view) → verify jobs before boundary become `excluded`.
5. Send synthetic suspicious login burst (2 failed + 1 novel device/city) → verify Worker transitions job `queued` → `completed`, creates `RiskAssessment` + `Alert` + informational `EventSequenceEvidence`, and Dashboard `Event investigation` drawer displays both `Assessment explanation` and `Informational sequence evidence`.

## Phase 7 — Rollback Procedure
- **Frontend / API**: Promote previous healthy deployment in Vercel Dashboard or `vercel rollback <deployment-url>`.
- **Worker**: Stop new worker container and restart previous image tag; uncommitted in-flight jobs automatically recover after 300s `LEASE_SECONDS`.
- **Schema**: Only downgrade if zero code depends on `c7e2a8f41d09` (`alembic downgrade b4e7c1a9d602` on staging Direct DSN).
