"""AWS CloudTrail event adapter for TRUSTRA."""
from __future__ import annotations

from src.ingestion.adapters.base import parse_utc_timestamp, resolve_identity

_EVENT_TYPE_MAP = {
    "ConsoleLogin": "login",
    "AssumeRole": "privilege_escalation",
    "AssumeRoleWithSAML": "login",
    "AssumeRoleWithWebIdentity": "login",
    "CreateAccessKey": "credential_change",
    "CreateUser": "account_change",
    "AttachUserPolicy": "privilege_escalation",
    "GetSecretValue": "sensitive_resource_access",
}


def normalize_cloudtrail_record(record: dict[str, object], identity_map: dict[str, str]) -> dict[str, object] | None:
    """Normalize an AWS CloudTrail record into a TRUSTRA event."""
    event_name = str(record.get("eventName") or "").strip()
    event_id = str(record.get("eventID") or "").strip()
    if not event_name or not event_id:
        raise ValueError("CloudTrail record must include eventName and eventID.")

    identity = record.get("userIdentity")
    if not isinstance(identity, dict):
        return None
    identity_type = str(identity.get("type") or "")
    if identity_type == "AWSService":
        return None

    mapped_user = resolve_identity(
        identity_map,
        identity.get("arn") if isinstance(identity.get("arn"), str) else None,
        identity.get("userName") if isinstance(identity.get("userName"), str) else None,
        identity.get("principalId") if isinstance(identity.get("principalId"), str) else None,
    )

    utc_ts = parse_utc_timestamp(str(record["eventTime"]))
    error_code = record.get("errorCode")
    response_elements = record.get("responseElements")
    console_failed = (
        event_name == "ConsoleLogin"
        and isinstance(response_elements, dict)
        and str(response_elements.get("ConsoleLogin") or "").lower() == "failure"
    )
    success = not bool(error_code) and not console_failed

    ip_addr = str(record.get("sourceIPAddress") or "").strip() or None
    if ip_addr and not any(ch.isdigit() for ch in ip_addr):
        ip_addr = None  # Service DNS names (e.g. cloudformation.amazonaws.com) are not IP addresses.

    region = str(record.get("awsRegion") or "").strip() or None
    user_agent = str(record.get("userAgent") or "").strip() or None

    return {
        "user_external_id": mapped_user,
        "external_event_id": f"aws_cloudtrail:{event_id}",
        "source": "aws_cloudtrail",
        "event_type": _EVENT_TYPE_MAP.get(event_name, "api_call"),
        "timestamp": utc_ts.isoformat(),
        "device_id": user_agent[:128] if user_agent else "aws-console",
        "ip_address": ip_addr,
        "region": region,
        "success": success,
        "payload": {
            "ocsf_class_uid": 3002 if event_name == "ConsoleLogin" else 6003,
            "aws_event_name": event_name,
            "aws_event_source": record.get("eventSource"),
            "aws_account_id": record.get("recipientAccountId"),
            "error_code": error_code,
        },
    }
