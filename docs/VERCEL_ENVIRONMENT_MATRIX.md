# TRUSTRA — Vercel Staging Environment Variable Matrix

> **Rules**: Never reuse local `.env` values. Never place secrets or DB URLs in `VITE_*` variables. Never commit secrets to Git.

| Variable | Scope | Secret? | Example / Format | Notes |
| --- | --- | --- | --- | --- |
| `ENVIRONMENT` | API, Worker | No | `staging` | **Must not** be `test` (which enforces `trustra_test` DB guard). |
| `DATABASE_URL` | API (pooled) / Worker (direct) | **Yes** | `postgresql://user:pass@ep-xxx.ap-southeast-1.aws.neon.tech/trustra_staging?sslmode=require` | Parsed by `src/db/database.py` (`postgres://` auto-normalized to `postgresql+psycopg://`). |
| `DATABASE_SSLMODE` | API, Worker | No | `require` | Enforces TLS if not already present in `DATABASE_URL`. |
| `DATABASE_POOL_SIZE` | API, Worker | No | `5` | Conservative serverless pool size per instance. |
| `DATABASE_MAX_OVERFLOW` | API, Worker | No | `5` | Caps burst connections per instance. |
| `INGESTION_API_KEY` | API, Producer | **Yes** | `<32+ byte secrets.token_urlsafe(32)>` | Enforced on `POST /events` (`X-TRUSTRA-Ingestion-Key`). Health reports `degraded` if unset. |
| `BASELINE_APPROVAL_TOKEN` | API (optional) | **Yes** | `<32+ byte secrets.token_urlsafe(32)>` | Optional secondary approval token if configured. |
| `CORS_ORIGINS` | API | No | `https://trustra-dashboard-staging.vercel.app` | Exact staging dashboard origin only — never `*`. |
| `MODEL_ARTIFACT_PATH` | API, Worker | No | `./artifacts/trustra_model.joblib` (API) / `/app/artifacts/trustra_model.joblib` (Worker) | Must match SHA-256 `ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546`. |
| `TRUSTRA_WORKER_ID` | Worker | No | `staging-worker-1` | Optional; defaults to `<hostname>-<pid>-<hex>`. |
| `VITE_API_BASE_URL` | Dashboard (Build) | No | `https://trustra-api-staging.vercel.app` | Compiled into Vite bundle; no localhost URL in staging build. |
| `PGPASSWORD` / Direct DSN | Migration CLI only | **Yes** | Direct (non-pooled) Postgres URL | Used only during manual `alembic upgrade head`, never in `apps/api/main.py`. |
