"""Create or promote an explicitly named first TRUSTRA administrator."""
import argparse
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path
import sys

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from pydantic import EmailStr, TypeAdapter, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings
from src.db.database import SessionLocal, engine
from src.db.models.audit_log import AuditLog
from src.db.models.user_account import AnalystSession, UserAccount
from src.security.auth import hash_password


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("email")
    parser.add_argument(
        "--promote-existing",
        action="store_true",
        help="Explicitly allow resetting and promoting an existing account.",
    )
    args = parser.parse_args()

    with engine.connect() as connection:
        current_revision = MigrationContext.configure(connection).get_current_revision()
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    head_revision = ScriptDirectory.from_config(config).get_current_head()
    if current_revision != head_revision:
        parser.error(f"Database migration is not current ({current_revision or 'unversioned'}; expected {head_revision}).")

    try:
        normalized_email = str(TypeAdapter(EmailStr).validate_python(args.email.strip())).lower()
    except ValidationError:
        parser.error("Provide a valid administrator email address.")
    with SessionLocal() as db:
        existing = db.query(UserAccount).filter_by(email=normalized_email).first()
        if existing and not args.promote_existing:
            parser.error("An account with this email already exists. Use --promote-existing only when you intend to reset and promote it.")

    print(f"Target database: {settings.database_name} ({settings.environment}).")
    if input(f"Type {settings.database_name} to confirm this target: ").strip() != settings.database_name:
        parser.error("Database target confirmation did not match.")
    if existing and input("Type PROMOTE to reset this account's password and grant active Admin access: ").strip() != "PROMOTE":
        parser.error("Existing-account promotion was not confirmed.")

    password = getpass("New administrator password (12+ characters): ")
    if len(password) < 12:
        parser.error("Password must be at least 12 characters.")
    with SessionLocal() as db:
        account = db.query(UserAccount).filter_by(email=normalized_email).first()
        if account is None:
            account = UserAccount(email=normalized_email, password_hash=hash_password(password), role="admin", status="active")
            db.add(account)
        else:
            if not args.promote_existing:
                parser.error("The account was created while confirmation was pending; use --promote-existing only if intended.")
            account.password_hash = hash_password(password)
            account.role = "admin"
            account.status = "active"
            db.query(AnalystSession).filter_by(account_id=account.id, revoked_at=None).update(
                {AnalystSession.revoked_at: datetime.now(timezone.utc)},
                synchronize_session=False,
            )
        db.flush()
        db.add(AuditLog(actor_account_id=None, action="provision_initial_admin", resource_type="analyst_account",
                        resource_id=str(account.id), audit_metadata={"promoted_existing": existing is not None}))
        db.commit()
    print("Administrator account provisioned.")


if __name__ == "__main__":
    main()
