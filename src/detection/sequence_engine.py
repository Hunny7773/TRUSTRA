"""Independent, interpretable BehavioralSequenceEngine MVP for TRUSTRA.

Design principles:
- Strictly event-time ordered: only events with timestamp < current.timestamp
  (with deterministic tie-breaking on (timestamp, event_id)) are eligible.
- Never invents session IDs, locations, or resource sensitivity flags.
- Missing telemetry skips rules that require it rather than raising false anomalies.
- Stateless per invocation so concurrent workers cannot cause data races.
- Documents exact MITRE ATT&CK v20.2 Detection Strategies and OCSF v1.10.0 class UIDs.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from src.detection.evidence import ContextualEvidence, SequenceFinding, compute_data_confidence
from src.features.extractor import is_missing_context_value, resolve_local_hour


@dataclass(frozen=True)
class SequenceEvent:
    """Normalized event view carrying optional real telemetry fields only."""

    event_id: str
    user_id: str
    event_type: str
    timestamp: datetime
    device_id: str | None = None
    location: str | None = None
    success: bool = True
    session_id: str | None = None
    auth_method: str | None = None
    host_id: str | None = None
    resource_id: str | None = None
    resource_sensitivity: str | None = None


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class BehavioralSequenceEngine:
    """Evaluate interpretable, bounded-window event-sequence rules without mutating state."""

    def __init__(
        self,
        *,
        auth_window_minutes: int = 30,
        privilege_window_minutes: int = 60,
        cooccur_window_minutes: int = 30,
        concurrent_window_minutes: int = 15,
        fail_burst_threshold: int = 2,
    ) -> None:
        self.auth_window_seconds = auth_window_minutes * 60
        self.privilege_window_seconds = privilege_window_minutes * 60
        self.cooccur_window_seconds = cooccur_window_minutes * 60
        self.concurrent_window_seconds = concurrent_window_minutes * 60
        self.fail_burst_threshold = fail_burst_threshold

    def assess_context(
        self,
        event: SequenceEvent,
        *,
        user_timezone: str | None = None,
    ) -> ContextualEvidence:
        """Compute explicit field-availability and telemetry-confidence metadata."""
        _, tz_source = resolve_local_hour(
            _to_utc(event.timestamp),
            user_timezone=user_timezone,
            require_trusted_timezone=True,
        )
        device_ok = not is_missing_context_value(event.device_id)
        location_ok = not is_missing_context_value(event.location)
        session_ok = not is_missing_context_value(event.session_id)
        auth_ok = not is_missing_context_value(event.auth_method)
        sens_ok = not is_missing_context_value(event.resource_sensitivity)
        return ContextualEvidence(
            timezone_source=tz_source,
            device_present=device_ok,
            location_present=location_ok,
            session_id_present=session_ok,
            auth_method_present=auth_ok,
            resource_sensitivity_present=sens_ok,
            data_confidence=compute_data_confidence(
                device_present=device_ok,
                location_present=location_ok,
                timezone_source=tz_source,
                session_id_present=session_ok,
            ),
        )

    def detect(
        self,
        event: SequenceEvent,
        history: Sequence[SequenceEvent],
        *,
        known_devices: set[str] | None = None,
        known_locations: set[str] | None = None,
    ) -> tuple[SequenceFinding, ...]:
        """Run all applicable sequence detectors strictly over prior event-time records."""
        current_ts = _to_utc(event.timestamp)
        clean_known_devices = {d for d in (known_devices or set()) if not is_missing_context_value(d)}
        clean_known_locations = {loc for loc in (known_locations or set()) if not is_missing_context_value(loc)}

        # Strictly earlier events only, sorted deterministically by (event_time, event_id).
        # Cross-user events are retained ONLY for session-ownership checks when session_id exists.
        prior_all = sorted(
            [e for e in history if _to_utc(e.timestamp) < current_ts],
            key=lambda e: (_to_utc(e.timestamp), e.event_id),
        )
        prior_user = [e for e in prior_all if e.user_id == event.user_id]
        findings: list[SequenceFinding] = []

        ev_type = event.event_type.lower()
        cur_dev_ok = not is_missing_context_value(event.device_id)
        cur_loc_ok = not is_missing_context_value(event.location)
        cur_sess_ok = not is_missing_context_value(event.session_id)

        # ------------------------------------------------------------------
        # 1. Multiple failed logins followed by successful login (DET0560)
        # ------------------------------------------------------------------
        if ev_type == "login" and event.success:
            recent_fails = [
                e for e in prior_user
                if e.event_type.lower() == "login"
                and not e.success
                and (current_ts - _to_utc(e.timestamp)).total_seconds() <= self.auth_window_seconds
            ]
            if len(recent_fails) >= self.fail_burst_threshold:
                novel_dev = cur_dev_ok and bool(clean_known_devices) and event.device_id not in clean_known_devices
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_AUTH_FAIL_THEN_SUCCESS",
                        title="Repeated authentication failures followed by success",
                        severity="HIGH" if novel_dev else "MEDIUM",
                        confidence="high" if novel_dev else "medium",
                        summary=(
                            f"{len(recent_fails)} failed login(s) preceded a successful login within "
                            f"{self.auth_window_seconds // 60}m"
                            + (" from a device outside the confirmed baseline." if novel_dev else ".")
                        ),
                        mitre_detection_strategy="DET0560",
                        ocsf_class_uid=3002,
                        correlating_event_ids=tuple(e.event_id for e in recent_fails[-5:]),
                        required_fields=("user_id", "event_type", "success", "timestamp"),
                    )
                )

        # ------------------------------------------------------------------
        # 2. Auth method change after recent failed auth (DET0560)
        # ------------------------------------------------------------------
        if ev_type == "login" and event.success and not is_missing_context_value(event.auth_method):
            recent_fail_methods = [
                e for e in prior_user
                if e.event_type.lower() == "login"
                and not e.success
                and not is_missing_context_value(e.auth_method)
                and e.auth_method != event.auth_method
                and (current_ts - _to_utc(e.timestamp)).total_seconds() <= self.auth_window_seconds
            ]
            if recent_fail_methods:
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_AUTH_METHOD_CHANGE",
                        title="Authentication method switched after failure",
                        severity="MEDIUM",
                        confidence="medium",
                        summary=f"Successful login using '{event.auth_method}' followed failed login using '{recent_fail_methods[-1].auth_method}'.",
                        mitre_detection_strategy="DET0560",
                        ocsf_class_uid=3002,
                        correlating_event_ids=(recent_fail_methods[-1].event_id,),
                        required_fields=("user_id", "event_type", "success", "auth_method", "timestamp"),
                    )
                )

        # ------------------------------------------------------------------
        # 3. Session ownership mismatch across user or device (DET0079)
        #    Requires trustworthy session_id; skipped otherwise.
        # ------------------------------------------------------------------
        if cur_sess_ok:
            same_session = [e for e in prior_all if e.session_id == event.session_id]
            cross_user = [e for e in same_session if e.user_id != event.user_id]
            cross_device = [
                e for e in same_session
                if e.user_id == event.user_id
                and cur_dev_ok
                and not is_missing_context_value(e.device_id)
                and e.device_id != event.device_id
            ]
            if cross_user:
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_SESSION_USER_MISMATCH",
                        title="Session identifier reused across different users",
                        severity="CRITICAL",
                        confidence="high",
                        summary=f"Session '{event.session_id}' was previously observed for user '{cross_user[-1].user_id}'.",
                        mitre_detection_strategy="DET0079",
                        ocsf_class_uid=3002,
                        correlating_event_ids=(cross_user[-1].event_id,),
                        required_fields=("session_id", "user_id", "timestamp"),
                    )
                )
            elif cross_device:
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_SESSION_DEVICE_MISMATCH",
                        title="Session identifier changed device",
                        severity="HIGH",
                        confidence="high",
                        summary=f"Session '{event.session_id}' moved from device '{cross_device[-1].device_id}' to '{event.device_id}'.",
                        mitre_detection_strategy="DET0079",
                        ocsf_class_uid=3002,
                        correlating_event_ids=(cross_device[-1].event_id,),
                        required_fields=("session_id", "user_id", "device_id", "timestamp"),
                    )
                )

            # 4. Activity after explicit logout for same trustworthy session_id
            prior_logouts = [e for e in same_session if e.user_id == event.user_id and e.event_type.lower() == "logout"]
            if prior_logouts and ev_type != "login":
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_ACTIVITY_AFTER_LOGOUT",
                        title="Activity observed after session logout",
                        severity="HIGH",
                        confidence="high",
                        summary=f"Event '{event.event_type}' used session '{event.session_id}' after it was logged out.",
                        mitre_detection_strategy="DET0079",
                        ocsf_class_uid=3002,
                        correlating_event_ids=(prior_logouts[-1].event_id,),
                        required_fields=("session_id", "user_id", "event_type", "timestamp"),
                    )
                )

        # ------------------------------------------------------------------
        # 5. Concurrent login sessions in different known/observed locations
        # ------------------------------------------------------------------
        if ev_type == "login" and event.success and cur_loc_ok:
            concurrent = [
                e for e in prior_user
                if e.event_type.lower() == "login"
                and e.success
                and not is_missing_context_value(e.location)
                and e.location != event.location
                and (current_ts - _to_utc(e.timestamp)).total_seconds() <= self.concurrent_window_seconds
            ]
            if concurrent:
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_CONCURRENT_LOCATIONS",
                        title="Concurrent successful logins from distinct locations",
                        severity="HIGH",
                        confidence="medium",
                        summary=(
                            f"Successful login in '{event.location}' occurred within "
                            f"{self.concurrent_window_seconds // 60}m of a login in '{concurrent[-1].location}'."
                        ),
                        mitre_detection_strategy="DET0560",
                        ocsf_class_uid=3002,
                        correlating_event_ids=(concurrent[-1].event_id,),
                        required_fields=("user_id", "event_type", "success", "location", "timestamp"),
                    )
                )

        # ------------------------------------------------------------------
        # 6. Account / privilege change followed by resource access (DET0096)
        # ------------------------------------------------------------------
        if ev_type in {"file_access", "api_call", "sensitive_resource_access"}:
            recent_priv = [
                e for e in prior_user
                if e.event_type.lower() in {"password_change", "privilege_escalation", "account_change", "credential_change"}
                and (current_ts - _to_utc(e.timestamp)).total_seconds() <= self.privilege_window_seconds
            ]
            if recent_priv:
                novel_dev = cur_dev_ok and bool(clean_known_devices) and event.device_id not in clean_known_devices
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_PRIV_CHANGE_THEN_ACCESS",
                        title="Account or privilege change followed by access",
                        severity="HIGH" if novel_dev else "MEDIUM",
                        confidence="high" if novel_dev else "medium",
                        summary=(
                            f"'{event.event_type}' followed '{recent_priv[-1].event_type}' within "
                            f"{self.privilege_window_seconds // 60}m."
                        ),
                        mitre_detection_strategy="DET0096",
                        ocsf_class_uid=3002,
                        correlating_event_ids=(recent_priv[-1].event_id,),
                        required_fields=("user_id", "event_type", "timestamp"),
                    )
                )

        # ------------------------------------------------------------------
        # 7. Novel device AND novel location co-occurring in window (DET0560)
        # ------------------------------------------------------------------
        if clean_known_devices and clean_known_locations:
            window_ev = [
                e for e in prior_user
                if (current_ts - _to_utc(e.timestamp)).total_seconds() <= self.cooccur_window_seconds
            ] + [event]
            has_novel_dev = any(
                not is_missing_context_value(e.device_id) and e.device_id not in clean_known_devices
                for e in window_ev
            )
            has_novel_loc = any(
                not is_missing_context_value(e.location) and e.location not in clean_known_locations
                for e in window_ev
            )
            if has_novel_dev and has_novel_loc and (
                (cur_dev_ok and event.device_id not in clean_known_devices)
                or (cur_loc_ok and event.location not in clean_known_locations)
            ):
                corr = tuple(
                    e.event_id for e in window_ev[:-1]
                    if (not is_missing_context_value(e.device_id) and e.device_id not in clean_known_devices)
                    or (not is_missing_context_value(e.location) and e.location not in clean_known_locations)
                )[-5:]
                findings.append(
                    SequenceFinding(
                        rule_id="SEQ_NOVEL_DEVICE_AND_LOCATION",
                        title="Baseline-novel device and location in the same window",
                        severity="HIGH",
                        confidence="high",
                        summary=(
                            f"Both a device and a location outside the confirmed baseline occurred within "
                            f"{self.cooccur_window_seconds // 60}m."
                        ),
                        mitre_detection_strategy="DET0560",
                        ocsf_class_uid=3002,
                        correlating_event_ids=corr,
                        required_fields=("user_id", "device_id", "location", "timestamp"),
                    )
                )

        # ------------------------------------------------------------------
        # 8. Corroborated suspicious logout (never flags routine logout alone)
        # ------------------------------------------------------------------
        if ev_type == "logout":
            novel_dev = cur_dev_ok and bool(clean_known_devices) and event.device_id not in clean_known_devices
            novel_loc = cur_loc_ok and bool(clean_known_locations) and event.location not in clean_known_locations
            if cur_sess_ok:
                session_logins = [
                    e for e in prior_user
                    if e.session_id == event.session_id and e.event_type.lower() == "login" and e.success
                ]
                if not session_logins and (novel_dev or novel_loc):
                    findings.append(
                        SequenceFinding(
                            rule_id="SEQ_ORPHAN_LOGOUT_NOVEL_CONTEXT",
                            title="Logout without matching login from novel context",
                            severity="MEDIUM",
                            confidence="medium",
                            summary=(
                                f"Logout for session '{event.session_id}' has no preceding login event and "
                                "originated from a device or location outside the confirmed baseline."
                            ),
                            mitre_detection_strategy="DET0079",
                            ocsf_class_uid=3002,
                            correlating_event_ids=(),
                            required_fields=("session_id", "user_id", "event_type", "timestamp"),
                        )
                    )

        return tuple(findings)
