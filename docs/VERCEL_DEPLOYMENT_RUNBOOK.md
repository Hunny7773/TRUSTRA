# TRUSTRA — Vercel Staging Deployment Runbook

> **Pre-condition**: Local `trustra` (`d15a6b4c92e1`) and `trustra_test` (`c7e2a8f41d09`) must NEVER be referenced or migrated during staging setup.

## Phase 1 — Create Staging PostgreSQL & Apply Migrations
> **Recommended Interactive One-Step Helper (`scripts/configure_neon_staging.py`)**: After creating your free Neon project, you can run:
> ```powershell
> .\.venv\Scripts\python.exe scripts\configure_neon_staging.py --admin-email <your-admin-email> --bundle-dir "<path-to-vercel-api-staging-bundle>"
> ```
> It prompts via hidden input (`getpass`) for both Neon URLs and your permanent Admin password, rejects `localhost` / `trustra` / `trustra_test`, runs `alembic upgrade head`, verifies all 13 tables, provisions your one-time Admin account, and sets `DATABASE_URL` privately in Vercel.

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
Run the one-time provisioning script **against the staging Direct DSN** (never copy local Admin hashes; disabled automatically once any Admin exists):
```powershell
$env:ENVIRONMENT = "staging"
$env:DATABASE_URL = "<STAGING_DIRECT_DATABASE_URL>"
$env:DATABASE_SSLMODE = "require"
.\.venv\Scripts\python.exe scripts\provision_admin.py admin@example.com
```
*(Prompts interactively via `getpass` for a 12+ character password twice; never pass passwords on the CLI.)*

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
   - `ANALYSIS_MODE=request_triggered`
   - `INLINE_ANALYSIS_TIMEOUT_SECONDS=10`
   - `ADMIN_RETRY_MAX_BATCH=10`
   - `DATABASE_URL=<STAGING_POOLED_DATABASE_URL>`
   - `DATABASE_SSLMODE=require`
   - `INGESTION_API_KEY=<GENERATED_STAGING_KEY>`
   - `CORS_ORIGINS=https://trustra-dashboard-staging.vercel.app`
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

## Phase 5 — Background Execution Mode (`$0/mo` Serverless vs Future Worker)
- **Zero-Cost Request-Triggered Mode (Default on Vercel Hobby staging)**:
  With `ANALYSIS_MODE=request_triggered`, `POST /events` commits the `Event` and `EventAnalysisJob` first, then executes `AnalysisWorker.process_one(job.id)` for that single job within `INLINE_ANALYSIS_TIMEOUT_SECONDS=10` without keeping a background daemon polling Neon. If any job stays `queued` or transitions to `failed` (or after baseline enrollment releases waiting jobs), use the Admin-only `POST /operations/analysis/retry` endpoint or the **Process queued / retry failed** button in the Overview dashboard.
- **Future External Container Worker (`deployment/vercel-worker/Dockerfile`, when scaling beyond low-volume staging)**:
  1. Build from repository root: `docker build --platform linux/amd64 -f deployment/vercel-worker/Dockerfile -t trustra-worker:staging .`
  2. Switch `ANALYSIS_MODE=worker` and deploy container with `ENVIRONMENT=staging`, `DATABASE_URL=<STAGING_DIRECT_DATABASE_URL>`, `DATABASE_SSLMODE=require`, `MODEL_ARTIFACT_PATH=/app/artifacts/trustra_model.joblib`.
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
