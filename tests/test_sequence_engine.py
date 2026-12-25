"""Comprehensive tests for BehavioralSequenceEngine and EvidenceReport."""
from __future__ import annotations

from datetime import datetime, timezone

from src.detection import (
    BehavioralSequenceEngine,
    ContextualEvidence,
    SequenceEvent,
    build_evidence_report,
)


def _se(
    eid: str,
    uid: str,
    etype: str,
    minute: int,
    *,
    dev: str | None = "dev-1",
    loc: str | None = "London",
    success: bool = True,
    session_id: str | None = None,
    auth_method: str | None = None,
) -> SequenceEvent:
    return SequenceEvent(
        event_id=eid,
        user_id=uid,
        event_type=etype,
        timestamp=datetime(2026, 7, 10, 10, minute, tzinfo=timezone.utc),
        device_id=dev,
        location=loc,
        success=success,
        session_id=session_id,
        auth_method=auth_method,
    )


def test_auth_fail_then_success_and_auth_method_change():
    engine = BehavioralSequenceEngine(fail_burst_threshold=2)
    hist = [
        _se("e1", "u1", "login", 0, success=False, auth_method="password"),
        _se("e2", "u1", "login", 2, success=False, auth_method="password"),
    ]
    cur = _se("e3", "u1", "login", 5, dev="dev-new", success=True, auth_method="fido2")
    findings = engine.detect(cur, hist, known_devices={"dev-1"}, known_locations={"London"})
    rule_ids = {f.rule_id for f in findings}
    assert "SEQ_AUTH_FAIL_THEN_SUCCESS" in rule_ids
    assert "SEQ_AUTH_METHOD_CHANGE" in rule_ids
    # Future event does not trigger earlier event
    assert not engine.detect(hist[0], [cur], known_devices={"dev-1"}, known_locations={"London"})


def test_session_ownership_and_post_logout_activity():
    engine = BehavioralSequenceEngine()
    login = _se("e1", "u1", "login", 0, dev="dev-1", session_id="sess-A")
    hijack_user = _se("e2", "u2", "file_access", 5, dev="dev-1", session_id="sess-A")
    hijack_dev = _se("e3", "u1", "file_access", 6, dev="dev-2", session_id="sess-A")
    logout = _se("e4", "u1", "logout", 10, dev="dev-1", session_id="sess-A")
    after_logout = _se("e5", "u1", "file_access", 12, dev="dev-1", session_id="sess-A")

    assert any(f.rule_id == "SEQ_SESSION_USER_MISMATCH" for f in engine.detect(hijack_user, [login]))
    assert any(f.rule_id == "SEQ_SESSION_DEVICE_MISMATCH" for f in engine.detect(hijack_dev, [login]))
    assert any(f.rule_id == "SEQ_ACTIVITY_AFTER_LOGOUT" for f in engine.detect(after_logout, [login, logout]))


def test_missing_session_id_and_routine_logout_do_not_trigger():
    engine = BehavioralSequenceEngine()
    login = _se("e1", "u1", "login", 0, dev="dev-1", loc="London", session_id="sess-ok")
    normal_logout = _se("e2", "u1", "logout", 20, dev="dev-1", loc="London", session_id="sess-ok")
    no_session_logout = _se("e3", "u1", "logout", 25, dev="dev-new", loc="Tokyo", session_id=None)

    assert engine.detect(normal_logout, [login], known_devices={"dev-1"}, known_locations={"London"}) == ()
    # No session_id => session rules skip cleanly (never invent session IDs)
    no_sess_rules = {f.rule_id for f in engine.detect(no_session_logout, [], known_devices={"dev-1"}, known_locations={"London"})}
    assert "SEQ_SESSION_USER_MISMATCH" not in no_sess_rules
    assert "SEQ_ACTIVITY_AFTER_LOGOUT" not in no_sess_rules
    assert "SEQ_ORPHAN_LOGOUT_NOVEL_CONTEXT" not in no_sess_rules


def test_benign_travel_known_device_vs_novel_device_and_location_cooccur():
    engine = BehavioralSequenceEngine()
    # Benign travel on known device does NOT fire SEQ_NOVEL_DEVICE_AND_LOCATION
    travel = _se("e1", "u1", "login", 10, dev="dev-1", loc="Paris")
    assert all(
        f.rule_id != "SEQ_NOVEL_DEVICE_AND_LOCATION"
        for f in engine.detect(travel, [], known_devices={"dev-1"}, known_locations={"London"})
    )
    # Novel device + novel location in same window fires HIGH
    both = _se("e2", "u1", "login", 12, dev="dev-rogue", loc="Paris")
    assert any(
        f.rule_id == "SEQ_NOVEL_DEVICE_AND_LOCATION" and f.severity == "HIGH"
        for f in engine.detect(both, [], known_devices={"dev-1"}, known_locations={"London"})
    )


def test_priv_change_then_access_and_orphan_logout():
    engine = BehavioralSequenceEngine()
    priv = _se("e1", "u1", "privilege_escalation", 0, dev="dev-1")
    access = _se("e2", "u1", "file_access", 10, dev="dev-new")
    assert any(
        f.rule_id == "SEQ_PRIV_CHANGE_THEN_ACCESS" and f.severity == "HIGH"
        for f in engine.detect(access, [priv], known_devices={"dev-1"}, known_locations={"London"})
    )
    orphan = _se("e3", "u1", "logout", 15, dev="dev-new", loc="Tokyo", session_id="sess-orphan")
    assert any(
        f.rule_id == "SEQ_ORPHAN_LOGOUT_NOVEL_CONTEXT"
        for f in engine.detect(orphan, [], known_devices={"dev-1"}, known_locations={"London"})
    )


def test_missing_telemetry_gives_low_confidence_and_never_triggers_false_novelty():
    engine = BehavioralSequenceEngine()
    sparse = _se("e1", "u1", "login", 0, dev=None, loc=None, session_id=None)
    ctx = engine.assess_context(sparse, user_timezone=None)
    assert ctx.data_confidence == "low"
    assert ctx.timezone_source == "unknown_timezone_low_confidence"
    assert engine.detect(sparse, [], known_devices={"dev-1"}, known_locations={"London"}) == ()


def test_evidence_report_never_claims_zero_weight_component_influenced_score():
    ctx = ContextualEvidence(
        timezone_source="trusted_iana_timezone",
        device_present=True,
        location_present=True,
        session_id_present=False,
        auth_method_present=False,
        resource_sensitivity_present=False,
        data_confidence="medium",
    )
    report = build_evidence_report(
        ml_score=0.91,
        ml_weight=1.0,
        rule_score=0.60,
        rule_level="HIGH",
        rule_reasons=("Activity from new device.",),
        rule_weight=0.0,
        baseline_deviation=0.5,
        baseline_version=2,
        sequence_findings=(),
        contextual_evidence=ctx,
        final_score=0.91,
        threshold=0.89,
        decision="ANOMALOUS",
    )
    assert report.ml_contributed_to_score is True
    assert report.rule_contributed_to_score is False
    assert any("behavioral_risk (weight=0.00" in s for s in report.informational_signals)
    assert not any("behavioral_risk" in s for s in report.score_contributors)
    assert "Activity from new device." not in report.reasons
