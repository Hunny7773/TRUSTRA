"""Linux auth.log (SSH/sudo) and auditd telemetry adapter for TRUSTRA."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

from src.ingestion.adapters.base import parse_utc_timestamp, resolve_identity

_SSH_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))\s+"
    r"(?P<host>\S+)\s+sshd\[\d+\]:\s+"
    r"(?P<outcome>Accepted|Failed)\s+(?P<method>\S+)\s+for\s+(?:invalid user\s+)?(?P<user>\S+)\s+"
    r"from\s+(?P<ip>\S+)\s+port\s+(?P<port>\d+)"
)

_SUDO_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2}))\s+"
    r"(?P<host>\S+)\s+sudo:\s+(?P<user>\S+)\s+:\s+.*COMMAND=(?P<cmd>.+)$"
)

_AUDITD_MSG_RE = re.compile(r"msg=audit\((?P<epoch>\d+(?:\.\d+)?):(?P<serial>\d+)\):")
_AUDITD_TYPE_RE = re.compile(r"type=(?P<type>\S+)")
_AUDITD_KV_RE = re.compile(r'(\w+)=(".*?"|\S+)')


def normalize_syslog_auth_line(line: str, identity_map: dict[str, str]) -> dict[str, object] | None:
    """Normalize an ISO-8601 syslog auth.log line (SSH or sudo) into a TRUSTRA event."""
    text = line.strip()
    if not text:
        return None

    ssh_match = _SSH_RE.match(text)
    if ssh_match:
        utc_ts = parse_utc_timestamp(ssh_match.group("ts"))
        host = ssh_match.group("host")[:128]
        user = ssh_match.group("user")
        if user in {"root", "nobody"} and user not in identity_map:
            return None
        mapped_user = resolve_identity(identity_map, user)
        success = ssh_match.group("outcome") == "Accepted"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return {
            "user_external_id": mapped_user,
            "external_event_id": f"{host}:linux_auth:{utc_ts.strftime('%Y%m%dT%H%M%SZ')}:{digest}",
            "source": "linux_auth",
            "event_type": "login",
            "timestamp": utc_ts.isoformat(),
            "device_id": host,
            "ip_address": ssh_match.group("ip"),
            "success": success,
            "payload": {
                "ocsf_class_uid": 3002,
                "ocsf_activity": "Logon" if success else "Logon Failure",
                "auth_method": ssh_match.group("method"),
                "source_port": int(ssh_match.group("port")),
                "facility": "sshd",
            },
        }

    sudo_match = _SUDO_RE.match(text)
    if sudo_match:
        utc_ts = parse_utc_timestamp(sudo_match.group("ts"))
        host = sudo_match.group("host")[:128]
        mapped_user = resolve_identity(identity_map, sudo_match.group("user"))
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        return {
            "user_external_id": mapped_user,
            "external_event_id": f"{host}:linux_sudo:{utc_ts.strftime('%Y%m%dT%H%M%SZ')}:{digest}",
            "source": "linux_auth",
            "event_type": "privilege_escalation",
            "timestamp": utc_ts.isoformat(),
            "device_id": host,
            "success": "incorrect password" not in text.lower(),
            "payload": {
                "ocsf_class_uid": 3002,
                "facility": "sudo",
                "command": sudo_match.group("cmd").strip()[:256],
            },
        }

    return None


def normalize_auditd_line(line: str, identity_map: dict[str, str], *, host: str = "linux-host") -> dict[str, object] | None:
    """Normalize a Linux auditd USER_AUTH / USER_LOGIN / USER_CMD record into a TRUSTRA event."""
    text = line.strip()
    if not text:
        return None
    type_match = _AUDITD_TYPE_RE.search(text)
    msg_match = _AUDITD_MSG_RE.search(text)
    if not type_match or not msg_match:
        return None
    record_type = type_match.group("type")
    if record_type not in {"USER_AUTH", "USER_LOGIN", "USER_CMD"}:
        return None

    fields = {k: v.strip("\"'") for k, v in _AUDITD_KV_RE.findall(text)}
    acct = fields.get("acct") or fields.get("uid")
    if not acct:
        return None
    mapped_user = resolve_identity(identity_map, acct)
    epoch = float(msg_match.group("epoch"))
    serial = msg_match.group("serial")
    utc_ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
    res = fields.get("res", "success").lower()
    success = res in {"success", "1", "yes"}
    ip_addr = fields.get("addr")
    if ip_addr in {None, "", "?", "::1", "127.0.0.1"}:
        ip_addr = None
    event_type = "privilege_escalation" if record_type == "USER_CMD" else "login"
    device_id = fields.get("hostname", host)[:128]

    return {
        "user_external_id": mapped_user,
        "external_event_id": f"{device_id}:auditd:{serial}:{int(epoch)}",
        "source": "linux_auditd",
        "event_type": event_type,
        "timestamp": utc_ts.isoformat(),
        "device_id": device_id,
        "ip_address": ip_addr,
        "success": success,
        "payload": {
            "ocsf_class_uid": 3002,
            "auditd_type": record_type,
            "auditd_serial": serial,
            "exe": fields.get("exe"),
            "terminal": fields.get("terminal"),
        },
    }
