"""Create and verify a custom-format backup of the configured TRUSTRA database."""
import argparse
import os
import shutil
import subprocess
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.config import settings


def postgres_tool(name: str) -> str:
    executable = shutil.which(name)
    if executable:
        return executable
    for version in ("19", "18"):
        candidate = Path(f"C:/Program Files/PostgreSQL/{version}/bin/{name}.exe")
        if candidate.is_file():
            return str(candidate)
    raise SystemExit(f"{name} was not found on PATH or in the supported PostgreSQL install paths.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New backup archive path; existing files are never overwritten.")
    args = parser.parse_args()
    if settings.database_name != "trustra":
        parser.error("This pre-migration backup command requires DATABASE_NAME=trustra.")
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error("The output path already exists; choose a new backup path.")
    output.parent.mkdir(parents=True, exist_ok=True)

    environment = os.environ.copy()
    environment["PGPASSWORD"] = settings.database_password.get_secret_value()
    connection = [
        f"--host={settings.database_host}",
        f"--port={settings.database_port}",
        f"--username={settings.database_user}",
        "--dbname=trustra",
    ]
    dump = subprocess.run(
        [postgres_tool("pg_dump"), "--format=custom", *connection, f"--file={output}"],
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if dump.returncode:
        raise SystemExit(f"pg_dump failed with exit code {dump.returncode}; any partial file was left untouched at {output}.")

    verification = subprocess.run(
        [postgres_tool("pg_restore"), "--list", str(output)],
        env=environment,
        capture_output=True,
        check=False,
    )
    if verification.returncode:
        raise SystemExit(f"pg_restore could not read the backup archive at {output}; the file was left untouched.")
    entries = sum(1 for line in verification.stdout.splitlines() if line and not line.startswith(b";"))
    print(f"Verified custom-format backup: {output} ({output.stat().st_size} bytes, {entries} archive entries).")


if __name__ == "__main__":
    main()
