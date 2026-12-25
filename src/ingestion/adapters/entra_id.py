"""Microsoft Entra ID (Azure AD) Sign-In log adapter for TRUSTRA."""
from __future__ import annotations

from src.ingestion.adapters.base import parse_utc_timestamp, resolve_identity


def normalize_entra_signin(record: dict[str, object], identity_map: dict[str, str]) -> dict[str, object] | None:
    """Normalize a Microsoft Entra ID Sign-In log entry into a TRUSTRA event."""
    signin_id = str(record.get("id") or "").strip()
    if not signin_id:
        raise ValueError("Entra ID sign-in record must include 'id'.")

    mapped_user = resolve_identity(
        identity_map,
        record.get("userPrincipalName") if isinstance(record.get("userPrincipalName"), str) else None,
        record.get("userId") if isinstance(record.get("userId"), str) else None,
    )

    utc_ts = parse_utc_timestamp(str(record["createdDateTime"]))
    status_obj = record.get("status")
    error_code = int(status_obj.get("errorCode", 0)) if isinstance(status_obj, dict) else 0
    success = error_code == 0

    location = record.get("location") if isinstance(record.get("location"), dict) else {}
    device = record.get("deviceDetail") if isinstance(record.get("deviceDetail"), dict) else {}
    device_id = (
        str(device.get("deviceId") or device.get("displayName") or record.get("appDisplayName") or "entra-client")[:128]
    )
    ip_addr = str(record.get("ipAddress") or "").strip() or None

    return {
        "user_external_id": mapped_user,
        "external_event_id": f"entra_id:{signin_id}",
        "source": "entra_id",
        "event_type": "login",
        "timestamp": utc_ts.isoformat(),
        "device_id": device_id,
        "ip_address": ip_addr,
        "country": str(location.get("countryOrRegion") or "").strip() or None,
        "region": str(location.get("state") or "").strip() or None,
        "city": str(location.get("city") or "").strip() or None,
        "success": success,
        "payload": {
            "ocsf_class_uid": 3002,
            "app_display_name": record.get("appDisplayName"),
            "client_app_used": record.get("clientAppUsed"),
            "conditional_access_status": record.get("conditionalAccessStatus"),
            "error_code": error_code,
            "risk_level_during_signin": record.get("riskLevelDuringSignIn"),
        },
    }
