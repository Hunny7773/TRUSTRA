"""Collect Windows Security logon events and send normalized records to TRUSTRA."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def normalize_record(record: dict, identity_map: dict[str, str]) -> dict | None:
    """Map Windows 4624/4625 into the TRUSTRA event contract."""
    event_id = int(record.get("event_id", 0))
    if event_id not in {4624, 4625}:
        raise ValueError("Only Windows Security logon event IDs 4624 and 4625 are supported.")
    username = str(record.get("target_user_name") or "").strip()
    domain = str(record.get("target_domain_name") or "").strip()
    if not username or username in {"-", "SYSTEM", "ANONYMOUS LOGON"}:
        return None
    mapped_user = identity_map.get(f"{domain}\\{username}") or identity_map.get(username)
    if not mapped_user:
        raise ValueError(f"Windows account at record {record.get('record_id')} has no monitored identity mapping.")
    record_id = int(record["record_id"])
    timestamp = datetime.fromisoformat(str(record["timestamp"]).replace("Z", "+00:00"))
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Windows event timestamp must include a timezone.")
    address = str(record.get("ip_address") or "").strip()
    if address in {"", "-", "::1", "127.0.0.1"}:
        address = None
    computer_name = str(record.get("computer_name") or "unknown")[:128]
    utc_timestamp = timestamp.astimezone(timezone.utc)
    return {
        "user_external_id": mapped_user,
        "external_event_id": f"{computer_name}:security:{record_id}:{utc_timestamp.strftime('%Y%m%dT%H%M%S.%fZ')}",
        "source": "windows_security",
        "event_type": "login",
        "timestamp": utc_timestamp.isoformat(),
        "device_id": computer_name,
        "ip_address": address,
        "success": event_id == 4624,
        "payload": {
            "provider": str(record.get("provider_name") or "Microsoft-Windows-Security-Auditing"),
            "channel": str(record.get("channel") or "Security"),
            "windows_event_id": event_id,
            "record_id": record_id,
            "logon_type": str(record.get("logon_type") or "")[:32],
        },
    }


def read_security_events(after_record_id: int, limit: int) -> list[dict]:
    if os.name != "nt":
        raise RuntimeError("The Windows Security collector must run on Windows.")
    powershell = r"""
$After = __AFTER__
$Limit = __LIMIT__
$XPath = "*[System[(EventID=4624 or EventID=4625) and (EventRecordID > $After)]]"
$Rows = Get-WinEvent -LogName 'Security' -FilterXPath $XPath -MaxEvents $Limit -ErrorAction Stop |
  Sort-Object RecordId | ForEach-Object {
    [xml]$Xml = $_.ToXml()
    $Data = @{}
    foreach ($Item in $Xml.Event.EventData.Data) { $Data[$Item.Name] = $Item.'#text' }
    [pscustomobject]@{
      record_id = $_.RecordId; event_id = $_.Id; timestamp = $_.TimeCreated.ToUniversalTime().ToString('o')
      computer_name = $_.MachineName; provider_name = $_.ProviderName; channel = $_.LogName
      target_user_name = $Data['TargetUserName']; target_domain_name = $Data['TargetDomainName']
      ip_address = $Data['IpAddress']; logon_type = $Data['LogonType']
    }
  }
if ($null -eq $Rows) { '[]' } else { ConvertTo-Json -InputObject @($Rows) -Depth 5 -Compress }
""".replace("__AFTER__", str(after_record_id)).replace("__LIMIT__", str(limit))
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", powershell],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError("Windows Security log query failed. Run with an account permitted to read the Security log.")
    parsed = json.loads(completed.stdout or "[]")
    return parsed if isinstance(parsed, list) else [parsed]


def save_checkpoint(path: Path, record_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        json.dump({"last_record_id": record_id}, temporary)
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, path)


def post_event(api_url: str, api_key: str, event: dict) -> bool:
    request = Request(
        f"{api_url.rstrip('/')}/events",
        data=json.dumps(event).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-TRUSTRA-Ingestion-Key": api_key},
        method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            return response.status == 201
    except HTTPError as exc:
        if exc.code == 409:
            return False
        raise RuntimeError(f"TRUSTRA rejected a Windows event with HTTP {exc.code}.") from exc
    except URLError as exc:
        raise RuntimeError("TRUSTRA API could not be reached.") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-map", type=Path, required=True, help="JSON object mapping Windows account names to existing TRUSTRA external IDs.")
    parser.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("LOCALAPPDATA", Path.home())) / "TRUSTRA" / "windows-security-checkpoint.json")
    parser.add_argument("--max-events", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.max_events <= 10000:
        parser.error("--max-events must be between 1 and 10000.")
    api_key = os.environ.get("INGESTION_API_KEY", "")
    if not api_key:
        parser.error("Set INGESTION_API_KEY in the collector process environment.")
    api_url = os.environ.get("TRUSTRA_API_URL", "http://127.0.0.1:8000")
    identity_map = json.loads(args.identity_map.read_text(encoding="utf-8"))
    if not isinstance(identity_map, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip() for k, v in identity_map.items()):
        parser.error("Identity map must be a JSON object of non-empty account-name to external-ID strings.")
    if args.checkpoint.exists():
        last_record_id = int(json.loads(args.checkpoint.read_text(encoding="utf-8"))["last_record_id"])
    else:
        last_record_id = 0
    records = read_security_events(last_record_id, args.max_events)
    accepted = duplicates = skipped = 0
    for record in records:
        event = normalize_record(record, identity_map)
        if event is None:
            skipped += 1
            last_record_id = int(record["record_id"])
            save_checkpoint(args.checkpoint, last_record_id)
            continue
        was_created = post_event(api_url, api_key, event)
        accepted += int(was_created)
        duplicates += int(not was_created)
        last_record_id = int(record["record_id"])
        save_checkpoint(args.checkpoint, last_record_id)
    print(f"Windows Security records handled: {len(records)}; accepted: {accepted}; duplicates: {duplicates}; skipped system events: {skipped}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        print(f"Windows Security collection failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
