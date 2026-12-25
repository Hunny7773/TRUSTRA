# TRUSTRA — Vercel Staging Deployment Plan (V3.1 Architecture)

## 1. Decision Gate: Account Plan, Region & Worker Hosting
Verified Vercel CLI state (`vercel whoami` → `hunny7773`, `vercel teams ls` → `Avengers (avengers-c387)`, Plan: **`hobby`**).

### Mandatory Worker Cost & Quota Gate
- **Vercel Hobby limits**: `5` Active CPU-hours/month, `420` GB-hours/month provisioned Daemon memory (a continuous 2 GiB instance exhausts 420 GB-hours in ~9 days; even 512 MiB 24/7 consumes ~360 GB-hours/month and risks exhausting Active CPU or hitting Beta Hobby restrictions without autoscaling).
- **Recommended Staging Architecture (Two Vercel Projects + Managed Postgres + Fallback Worker)**:
  1. **Project A (`trustra-dashboard-staging`)**: React + TypeScript + Vite static SPA on Vercel (`root = apps/dashboard`).
  2. **Project B (`trustra-api-staging`)**: FastAPI Python 3.14 serverless API on Vercel (`root = .`, `[tool.vercel] entrypoint = "apps.api.main:app"`, `vercel.json` `maxDuration = 30`, bundle ~295 MB < 500 MB limit).
  3. **Persistent Worker (`src/worker/analysis_worker.py`)**:
     - **Option 1 (Default Fallback on Hobby — Recommended until Pro upgrade)**: Deploy `deployment/vercel-worker/Dockerfile` on an external container runner:
       - **Fly.io** (`shared-cpu-1x`, 512 MB RAM): ~$3.69/month continuous (no permanent free tier).
       - **Railway** (Hobby $5/mo base credit, metered CPU/RAM): ~$7–$10/month.
       - **Render** (Background Worker 512 MB): ~$7/month (free tier only covers web services, not workers).
       - **Google Cloud Run** (Worker Pool / Jobs): $0 if intermittent within monthly free tier, ~$10–$15/month if continuous 24/7.
     - **Option 2 (Vercel Daemon — Requires Vercel Pro upgrade + explicit authorization)**: Enable `deployment/vercel-worker/vercel.daemon.example.json` (`daemons.trustra-analysis-worker`, `root = "."`, `entrypoint = "deployment/vercel-worker/Dockerfile"`, `instances = { "sin1": 1 }`). Note: Daemons run only in Production deployments of the staging project (not Preview deployments) and receive zero inbound HTTP traffic.

## 2. Routing Strategy (Why Two Separate Projects, Not Same-Origin Services Rewrite)
- TRUSTRA's FastAPI routes already use top-level paths (`/health`, `/model`, `/users`, `/events`, `/alerts`, `/operations/analysis`, `/auth/*`, `/audit`, `/risk/analyze`) and `apps/dashboard` uses client-side state (`VITE_API_BASE_URL`) without `/api` prefixes.
- Prepending `/api` via Vercel Services would break existing ingestion clients and API compatibility. Separate Vercel projects preserve every route unchanged and allow independent rollback.

## 3. Staging PostgreSQL Provider Comparison (Vercel Marketplace)
| Provider | Free Tier | Pooling | Direct vs Pooled | SSL | Region Recommendation |
| --- | --- | --- | --- | --- | --- |
| **Neon (Recommended)** | $0 perpetual (512 MB, 1 GB RAM / 0.25 vCPU, 5 GB egress, scale-to-zero without permanent pause) | Built-in PgBouncer (10,000 pooled) | Pooled URI for API functions; Direct URI for Alembic + long-running worker | `sslmode=require` | `aws-ap-southeast-1` (Singapore — nearest supported region to India) paired with Vercel `sin1` |
| **Prisma Postgres** | $0 perpetual (200k ops/mo, 2 GB storage) | Built-in (`DATABASE_URL_POOLED`) | `DATABASE_URL` (direct) + `DATABASE_URL_POOLED` | `sslmode=require` | Nearest supported region (`ap-southeast-1` / `us-east-1`) |
| **Supabase** | $0 perpetual (500 MB, auto-pauses after 7 days inactivity) | Supavisor (`:6543` transaction, `:5432` session) | Transaction pooler for API; Session/Direct for worker & Alembic | `sslmode=require` | `ap-south-1` (Mumbai) or `ap-southeast-1` (Singapore) |

**Connection Mode Note**: `AnalysisWorker` relies on `FOR UPDATE SKIP LOCKED` transactions and `LISTEN/session` locks — connect the worker to the **direct** (or Supabase session-mode `:5432`) connection string, while serverless FastAPI functions may use the **pooled** connection string (`DATABASE_POOL_SIZE=5`, `DATABASE_MAX_OVERFLOW=5`).

## 4. Target Regions
- **Vercel API & Dashboard**: `sin1` (Singapore — nearest low-latency region to India with full Python/Node support and matching AWS `ap-southeast-1` Neon/Supabase Postgres).
- **Important**: Do **not** provision paid plans, paid databases, or paid worker instances without explicit operator approval.
