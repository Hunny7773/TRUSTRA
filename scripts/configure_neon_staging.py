"""Securely initialize Neon staging Postgres, run migrations, provision initial Admin, and wire Vercel API."""
from __future__ import annotations

import argparse
import os
import subprocess
from getpass import getpass
from pathlib import Path
import sys

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.provision_admin import BootstrapError, bootstrap_initial_admin

REQUIRED_TABLES = (
    "user_accounts",
    "analyst_sessions",
    "users",
    "events",
    "event_analysis_jobs",
    "behavior_baselines",
    "behavior_baseline_versions",
    "risk_assessments",
    "risk_factors",
    "alerts",
    "audit_logs",
    "analysis_worker_heartbeats",
    "event_sequence_evidences",
)


class StagingTargetError(ValueError):
    """Raised when a target connection string fails local-safety or SSL checks."""


def validate_staging_dsn(raw_dsn: str) -> URL:
    """Parse and verify a non-local staging PostgreSQL DSN without exposing credentials."""
    cleaned = raw_dsn.strip()
    if not cleaned:
        raise StagingTargetError("Connection string cannot be empty.")
    parsed = make_url(cleaned)
    if parsed.drivername in {"postgres", "postgresql"}:
        parsed = parsed.set(drivername="postgresql+psycopg")
    if parsed.drivername != "postgresql+psycopg":
        raise StagingTargetError("Expected a PostgreSQL connection string.")
    host = (parsed.host or "").strip().lower()
    database = (parsed.database or "").strip()
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        raise StagingTargetError("Staging connection string must point to a remote hosted database, not localhost.")
    if database in {"trustra", "trustra_test", ""}:
        raise StagingTargetError(f"Refusing to run staging setup against protected/invalid database '{database}'.")
    if "sslmode" not in parsed.query:
        parsed = parsed.update_query_dict({"sslmode": "require"})
    return parsed


def verify_staging_schema(direct_url: URL) -> tuple[str | None, list[str]]:
    """Verify Alembic head revision and all 13 required TRUSTRA staging tables."""
    head_rev = ScriptDirectory.from_config(Config(str(PROJECT_ROOT / "alembic.ini"))).get_current_head()
    check_engine = create_engine(direct_url, pool_pre_ping=True, connect_args={"connect_timeout": 10})
    try:
        with check_engine.connect() as conn:
            current_rev = MigrationContext.configure(conn).get_current_revision()
            existing_tables = set(inspect(conn).get_table_names(schema="public"))
        missing = [table for table in REQUIRED_TABLES if table not in existing_tables]
        if current_rev != head_rev:
            raise StagingTargetError(f"Staging Alembic revision is {current_rev!r}; expected {head_rev!r}.")
        if missing:
            raise StagingTargetError(f"Missing required staging tables: {', '.join(missing)}")
        return current_rev, sorted(existing_tables)
    finally:
        check_engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admin-email", required=True, help="Email address for the permanent initial Admin account.")
    parser.add_argument(
        "--bundle-dir",
        default=str(PROJECT_ROOT),
        help="Directory linked to trustra-api-staging for setting Vercel DATABASE_URL (defaults to repo root or staging bundle).",
    )
    args = parser.parse_args()

    print("=== TRUSTRA Zero-Cost Neon Staging Setup ===")
    print("Tip: In Neon Console, copy both the Direct URL (migrations/bootstrap) and Pooled URL (Vercel API).")
    raw_direct = getpass("1) Paste Neon DIRECT connection string (hidden input): ")
    direct_url = validate_staging_dsn(raw_direct)
    raw_pooled = getpass("2) Paste Neon POOLED connection string (hidden input, Enter to reuse Direct): ")
    pooled_url = validate_staging_dsn(raw_pooled) if raw_pooled.strip() else direct_url

    print(f"Verified staging host: {direct_url.host}")
    print(f"Verified staging database: {direct_url.database} (non-local, non-trustra)")
    if input(f"Type {direct_url.database} to run Alembic migrations on this hosted database: ").strip() != direct_url.database:
        raise SystemExit("Cancelled: target confirmation did not match.")

    env = os.environ.copy()
    env["ENVIRONMENT"] = "staging"
    env["DATABASE_URL"] = direct_url.render_as_string(hide_password=False)
    env["DATABASE_SSLMODE"] = "require"
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=str(PROJECT_ROOT), env=env, check=True)

    revision, tables = verify_staging_schema(direct_url)
    print(f"Alembic migration verified at head {revision} ({len(tables)} public tables).")

    admin_pw = getpass("3) New permanent Admin password (12+ chars): ")
    confirm_pw = getpass("4) Confirm Admin password: ")
    if admin_pw != confirm_pw:
        raise SystemExit("Passwords did not match.")

    admin_engine = create_engine(direct_url, pool_pre_ping=True, connect_args={"connect_timeout": 10})
    AdminSession = sessionmaker(bind=admin_engine, autoflush=False, autocommit=False, expire_on_commit=False)
    try:
        with AdminSession.begin() as db:
            account = bootstrap_initial_admin(db, args.admin_email, admin_pw)
            print(f"Provisioned permanent initial Admin account: {account.email}")
    except BootstrapError as exc:
        raise SystemExit(f"Bootstrap skipped/failed: {exc}")
    finally:
        admin_engine.dispose()

    vercel_cmd = "vercel.cmd" if os.name == "nt" else "vercel"
    pooled_secret = pooled_url.set(drivername="postgresql").render_as_string(hide_password=False)
    subprocess.run(
        [vercel_cmd, "env", "add", "DATABASE_URL", "production", "--yes", "--force"],
        cwd=args.bundle_dir,
        input=pooled_secret + "\n",
        text=True,
        check=True,
    )
    print("Configured DATABASE_URL privately on Vercel trustra-api-staging.")
    print("Next: redeploy trustra-api-staging (`vercel deploy --prod --yes`) and probe /health & sign in.")


if __name__ == "__main__":
    main()
