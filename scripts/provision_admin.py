"""Create the one-time initial TRUSTRA administrator account securely."""
import argparse
from datetime import datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import subprocess
import sys

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings
from src.db.database import DATABASE_URL, SessionLocal, engine
from src.db.models.audit_log import AuditLog
from src.db.models.user_account import AnalystSession, UserAccount
from src.security.auth import hash_password

INITIAL_ADMIN_BOOTSTRAP_LOCK_KEY = 72819432


class BootstrapError(RuntimeError):
    """Raised when one-time administrator provisioning cannot safely proceed."""


def bootstrap_initial_admin(
    db: Session,
    email: str,
    password: str,
    *,
    promote_existing: bool = False,
) -> UserAccount:
    """Create the first Admin account atomically; fails once any Admin exists."""
    normalized_email = str(TypeAdapter(EmailStr).validate_python(email.strip())).lower()
    if len(password) < 12:
        raise BootstrapError("Password must be at least 12 characters.")

    if db.bind is not None and db.bind.dialect.name == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": INITIAL_ADMIN_BOOTSTRAP_LOCK_KEY})

    existing_admin = db.query(UserAccount).filter_by(role="admin").with_for_update().first()
    if existing_admin is not None:
        raise BootstrapError(
            "Initial bootstrap is disabled because an administrator account already exists. "
            "Sign in with your administrator account and use POST /auth/accounts to provision additional operators."
        )

    account = db.query(UserAccount).filter_by(email=normalized_email).with_for_update().first()
    promoted = account is not None
    if account is None:
        account = UserAccount(
            email=normalized_email,
            password_hash=hash_password(password),
            role="admin",
            status="active",
        )
        db.add(account)
    else:
        if not promote_existing:
            raise BootstrapError(
                "An account with this email already exists. Use --promote-existing only when promoting a non-admin account."
            )
        account.password_hash = hash_password(password)
        account.role = "admin"
        account.status = "active"
        db.query(AnalystSession).filter_by(account_id=account.id, revoked_at=None).update(
            {AnalystSession.revoked_at: datetime.now(timezone.utc)},
            synchronize_session=False,
        )
    db.flush()
    db.add(
        AuditLog(
            actor_account_id=None,
            action="provision_initial_admin",
            resource_type="analyst_account",
            resource_id=str(account.id),
            audit_metadata={"promoted_existing": promoted},
        )
    )
    return account


def load_neon_link(repo_root: Path = PROJECT_ROOT) -> tuple[str, str, str | None]:
    """Read linked Neon orgId, projectId, and optional branch from .neon."""
    neon_file = repo_root / ".neon"
    if not neon_file.is_file():
        raise BootstrapError("No .neon link file found in project root. Run `neon init` or pass DATABASE_URL.")
    data = json.loads(neon_file.read_text(encoding="utf-8"))
    project_id = str(data.get("projectId") or "").strip()
    org_id = str(data.get("orgId") or "").strip()
    branch = str(data.get("branch") or "").strip() or None
    if not project_id or not org_id:
        raise BootstrapError(".neon must contain projectId and orgId.")
    return org_id, project_id, branch


def resolve_neon_direct_url(repo_root: Path = PROJECT_ROOT) -> URL:
    """Resolve the direct non-local Neon PostgreSQL URL from the linked .neon project without printing it."""
    org_id, project_id, branch = load_neon_link(repo_root)
    cmd = [
        "neon.cmd" if os.name == "nt" else "neon",
        "connection-string",
        "--project-id",
        project_id,
        "--org-id",
        org_id,
    ]
    if branch:
        cmd.extend(["--branch", branch])
    raw_dsn = subprocess.check_output(cmd, cwd=str(repo_root), text=True).strip()
    parsed = make_url(raw_dsn)
    if parsed.drivername in {"postgres", "postgresql"}:
        parsed = parsed.set(drivername="postgresql+psycopg")
    host = (parsed.host or "").strip().lower()
    database = (parsed.database or "").strip()
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        raise BootstrapError("Linked Neon connection resolved to localhost; aborting.")
    if database in {"trustra", "trustra_test", ""}:
        raise BootstrapError(f"Refusing to run Neon bootstrap against protected database '{database}'.")
    if "sslmode" not in parsed.query:
        parsed = parsed.update_query_dict({"sslmode": "require"})
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email")
    parser.add_argument(
        "--neon",
        action="store_true",
        help="Target the linked hosted Neon project from .neon instead of local .env database settings.",
    )
    parser.add_argument(
        "--promote-existing",
        action="store_true",
        help="Explicitly allow resetting and promoting an existing non-admin account before any Admin exists.",
    )
    args = parser.parse_args()

    active_engine = engine
    active_url = DATABASE_URL
    active_env = settings.environment
    active_session_maker = SessionLocal
    dispose_after = False
    if args.neon:
        try:
            active_url = resolve_neon_direct_url()
        except (BootstrapError, subprocess.CalledProcessError, OSError, ValueError) as exc:
            parser.error(f"Could not resolve linked Neon database: {exc}")
        active_engine = create_engine(active_url, pool_pre_ping=True, connect_args={"connect_timeout": 10})
        active_session_maker = sessionmaker(bind=active_engine, autoflush=False, autocommit=False, expire_on_commit=False)
        active_env = "staging"
        dispose_after = True

    try:
        with active_engine.connect() as connection:
            current_revision = MigrationContext.configure(connection).get_current_revision()
        config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
        head_revision = ScriptDirectory.from_config(config).get_current_head()
        if current_revision != head_revision:
            parser.error(f"Database migration is not current ({current_revision or 'unversioned'}; expected {head_revision}).")

        try:
            normalized_email = str(TypeAdapter(EmailStr).validate_python(args.email.strip())).lower()
        except ValidationError:
            parser.error("Provide a valid administrator email address.")

        target_db = active_url.database or settings.database_name
        target_host = active_url.host or settings.database_host
        with active_session_maker() as db:
            if db.query(UserAccount).filter_by(role="admin").first() is not None:
                parser.error(
                    "Initial bootstrap is disabled because an administrator account already exists. "
                    "Sign in as your existing Admin instead of creating another."
                )
            existing = db.query(UserAccount).filter_by(email=normalized_email).first()
            if existing and not args.promote_existing:
                parser.error("An account with this email already exists. Use --promote-existing only when intended.")

        print(f"Target host: {target_host}")
        print(f"Target database: {target_db} ({active_env}, revision {current_revision}).")
        if input(f"Type {target_db} to confirm this target: ").strip() != target_db:
            parser.error("Database target confirmation did not match.")
        if existing and input("Type PROMOTE to reset this account's password and grant active Admin access: ").strip() != "PROMOTE":
            parser.error("Existing-account promotion was not confirmed.")

        password = getpass("New administrator password (12+ characters): ")
        if len(password) < 12:
            parser.error("Password must be at least 12 characters.")
        confirm_password = getpass("Confirm administrator password: ")
        if password != confirm_password:
            parser.error("Passwords did not match.")

        try:
            with active_session_maker.begin() as db:
                bootstrap_initial_admin(db, normalized_email, password, promote_existing=args.promote_existing)
        except BootstrapError as exc:
            parser.error(str(exc))
        print("Initial administrator account provisioned permanently.")
    finally:
        if dispose_after:
            active_engine.dispose()


if __name__ == "__main__":
    main()
