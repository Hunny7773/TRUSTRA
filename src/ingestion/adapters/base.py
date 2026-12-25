"""Shared checkpointing, UTC normalization, and API forwarding for telemetry adapters."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp with timezone and convert to UTC."""
    dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Telemetry timestamp must include an explicit timezone offset.")
    return dt.astimezone(timezone.utc)


def resolve_identity(identity_map: dict[str, str], *candidates: str | None) -> str:
    """Resolve the first matching non-empty identity candidate to a TRUSTRA external_id."""
    for candidate in candidates:
        if not candidate:
            continue
        key = str(candidate).strip()
        if key in identity_map:
            return identity_map[key]
        lowered = key.lower()
        if lowered in identity_map:
            return identity_map[lowered]
    raise ValueError(f"No monitored identity mapping found for candidates: {[c for c in candidates if c]}")


def load_checkpoint(path: Path) -> dict[str, object]:
    """Load a JSON checkpoint file if present."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(path: Path, state: dict[str, object]) -> None:
    """Atomically persist a JSON checkpoint file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(state, tmp)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def post_event(api_url: str, api_key: str, event: dict[str, object], *, timeout: int = 15) -> bool:
    """Forward a normalized TRUSTRA event; return True if created, False if duplicate (409)."""
    if not api_key:
        raise ValueError("INGESTION_API_KEY must be provided to forward events.")
    req = Request(
        f"{api_url.rstrip('/')}/events",
        data=json.dumps(event).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-TRUSTRA-Ingestion-Key": api_key},
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.status == 201
    except HTTPError as exc:
        if exc.code == 409:
            return False
        raise RuntimeError(f"TRUSTRA rejected event with HTTP {exc.code}.") from exc
    except URLError as exc:
        raise RuntimeError("TRUSTRA API could not be reached.") from exc
