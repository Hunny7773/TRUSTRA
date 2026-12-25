from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from src.ingestion.adapters import (
    normalize_auditd_line,
    normalize_cloudtrail_record,
    normalize_entra_signin,
    normalize_syslog_auth_line,
)
from tests.test_database_api import authenticate_admin, cleanup_user


def test_linux_auth_and_auditd_normalization():
    imap = {"jdoe": "emp-101"}

    ssh_ok = (
        "2026-12-24T10:15:30+05:30 app-srv-01 sshd[4412]: "
        "Accepted publickey for jdoe from 203.0.113.10 port 51234 ssh2"
    )
    ev1 = normalize_syslog_auth_line(ssh_ok, imap)
    assert ev1 is not None
    assert ev1["user_external_id"] == "emp-101"
    assert ev1["source"] == "linux_auth"
    assert ev1["event_type"] == "login"
    assert ev1["success"] is True
    assert ev1["timestamp"].endswith("+00:00")
    assert ev1["ip_address"] == "203.0.113.10"
    assert ev1["payload"]["ocsf_class_uid"] == 3002

    ssh_fail = (
        "2026-12-24T10:16:00Z app-srv-01 sshd[4415]: "
        "Failed password for invalid user jdoe from 198.51.100.77 port 44444 ssh2"
    )
    ev2 = normalize_syslog_auth_line(ssh_fail, imap)
    assert ev2 is not None and ev2["success"] is False

    sudo_line = (
        "2026-12-24T10:17:00Z app-srv-01 sudo: jdoe : TTY=pts/0 ; PWD=/home/jdoe ; USER=root ; COMMAND=/bin/cat /etc/shadow"
    )
    ev3 = normalize_syslog_auth_line(sudo_line, imap)
    assert ev3 is not None and ev3["event_type"] == "privilege_escalation" and ev3["success"] is True

    auditd_line = (
        'type=USER_AUTH msg=audit(1798107420.123:9876): pid=2210 uid=0 auid=1000 ses=1 '
        'msg=\'op=PAM:authentication grantors=pam_unix acct="jdoe" exe="/usr/sbin/sshd" '
        'hostname=app-srv-01 addr=203.0.113.10 terminal=ssh res=success\''
    )
    ev4 = normalize_auditd_line(auditd_line, imap)
    assert ev4 is not None
    assert ev4["source"] == "linux_auditd"
    assert ev4["external_event_id"].startswith("app-srv-01:auditd:9876:")
    assert ev4["success"] is True

    with pytest.raises(ValueError):
        normalize_syslog_auth_line(
            "2026-12-24T10:15:30Z app-srv-01 sshd[1]: Accepted password for unknown from 1.2.3.4 port 22 ssh2",
            imap,
        )


def test_cloudtrail_and_entra_normalization():
    imap = {
        "arn:aws:iam::123456789012:user/alice": "emp-alice",
        "alice@example.com": "emp-alice",
    }

    ct_fail = {
        "eventID": "ct-evt-001",
        "eventName": "ConsoleLogin",
        "eventSource": "signin.amazonaws.com",
        "eventTime": "2026-12-24T11:00:00Z",
        "awsRegion": "us-east-1",
        "sourceIPAddress": "198.51.100.12",
        "userAgent": "Mozilla/5.0",
        "userIdentity": {"type": "IAMUser", "arn": "arn:aws:iam::123456789012:user/alice"},
        "responseElements": {"ConsoleLogin": "Failure"},
    }
    ev_ct = normalize_cloudtrail_record(ct_fail, imap)
    assert ev_ct is not None
    assert ev_ct["source"] == "aws_cloudtrail"
    assert ev_ct["event_type"] == "login"
    assert ev_ct["success"] is False
    assert ev_ct["external_event_id"] == "aws_cloudtrail:ct-evt-001"

    ct_service = {
        "eventID": "ct-evt-002",
        "eventName": "AssumeRole",
        "eventTime": "2026-12-24T11:01:00Z",
        "userIdentity": {"type": "AWSService"},
    }
    assert normalize_cloudtrail_record(ct_service, imap) is None

    entra_ok = {
        "id": "entra-signin-991",
        "createdDateTime": "2026-12-24T11:05:00Z",
        "userPrincipalName": "alice@example.com",
        "ipAddress": "203.0.113.55",
        "appDisplayName": "Microsoft 365",
        "status": {"errorCode": 0},
        "location": {"city": "Ahmedabad", "state": "Gujarat", "countryOrRegion": "IN"},
        "deviceDetail": {"deviceId": "dev-win-11"},
    }
    ev_entra = normalize_entra_signin(entra_ok, imap)
    assert ev_entra is not None
    assert ev_entra["source"] == "entra_id"
    assert ev_entra["city"] == "Ahmedabad"
    assert ev_entra["country"] == "IN"
    assert ev_entra["success"] is True


def test_adapters_ingest_end_to_end_with_duplicate_protection():
    ext_id = f"adapter-user-{uuid4().hex[:8]}"
    imap = {"alice@example.com": ext_id, "jdoe": ext_id}
    with TestClient(app) as client:
        authenticate_admin(client)
        try:
            assert client.post("/users", json={"external_id": ext_id, "name": "Adapter Test User"}).status_code == 201
            ev = normalize_entra_signin(
                {
                    "id": f"signin-{uuid4().hex[:8]}",
                    "createdDateTime": "2026-12-24T12:00:00Z",
                    "userPrincipalName": "alice@example.com",
                    "ipAddress": "203.0.113.99",
                    "status": {"errorCode": 0},
                    "location": {"city": "Pune", "countryOrRegion": "IN"},
                },
                imap,
            )
            headers = {"X-TRUSTRA-Ingestion-Key": "test-ingestion-key"}
            created = client.post("/events", json=ev, headers=headers)
            assert created.status_code == 201
            assert created.json()["source"] == "entra_id"
            dup = client.post("/events", json=ev, headers=headers)
            assert dup.status_code == 409
        finally:
            cleanup_user(ext_id)
