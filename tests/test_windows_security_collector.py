from datetime import timezone

import pytest

from scripts.collect_windows_security import normalize_record


def sample_record(event_id: int = 4624) -> dict:
    return {
        "record_id": 4812,
        "event_id": event_id,
        "timestamp": "2026-12-24T05:30:00.0000000Z",
        "computer_name": "WS-1042",
        "provider_name": "Microsoft-Windows-Security-Auditing",
        "channel": "Security",
        "target_user_name": "jaya",
        "target_domain_name": "ACME",
        "ip_address": "203.0.113.8",
        "logon_type": "2",
    }


def test_maps_windows_success_and_failure_logon_records():
    identity_map = {"ACME\\jaya": "employee-1042"}
    success = normalize_record(sample_record(4624), identity_map)
    failure = normalize_record(sample_record(4625), identity_map)
    assert success["user_external_id"] == "employee-1042"
    assert success["external_event_id"].startswith("WS-1042:security:4812:")
    assert success["source"] == "windows_security"
    assert success["timestamp"].endswith("+00:00")
    assert success["success"] is True and failure["success"] is False
    assert success["payload"]["windows_event_id"] == 4624


def test_requires_explicit_identity_mapping_and_ignores_system_logons():
    with pytest.raises(ValueError, match="no monitored identity mapping"):
        normalize_record(sample_record(), {})
    system = sample_record()
    system["target_user_name"] = "SYSTEM"
    assert normalize_record(system, {}) is None


def test_rejects_unsupported_windows_event_ids():
    with pytest.raises(ValueError, match="Only Windows Security"):
        normalize_record(sample_record(4688), {"ACME\\jaya": "employee-1042"})
