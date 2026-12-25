from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.core.config import settings
from src.db.models.analysis_job import EventAnalysisJob
from src.db.models.baseline import BehaviorBaseline, BehaviorBaselineVersion
from src.db.models.event import Event
from src.db.models.risk import RiskAssessment
from src.db.models.user import User
from src.db.services.analysis_lifecycle import classify_event_job
from src.features.extractor import is_missing_context_value, resolve_local_hour

MIN_LOGIN_FAILURE_SUPPORT = 5


class BaselineEnrollmentError(ValueError):
    pass


class BaselineService:
    """Build immutable, reproducible snapshots from explicitly approved events."""

    def __init__(self, db: Session):
        self.db = db

    def enroll(
        self,
        user: User,
        event_ids: list[UUID],
        reason: str,
        *,
        reviewed_as_normal: bool,
        confirmed_benign_failure_ids: Sequence[UUID] | None = None,
        user_timezone: str | None = None,
    ) -> tuple[BehaviorBaseline, float]:
        user = self.db.scalar(select(User).where(User.id == user.id).with_for_update())
        if user is None:
            raise BaselineEnrollmentError("User no longer exists.")
        if not event_ids:
            raise BaselineEnrollmentError("At least one confirmed event is required.")
        if not reviewed_as_normal:
            raise BaselineEnrollmentError("An analyst must explicitly confirm the selected events as normal behavior.")
        if len(set(event_ids)) != len(event_ids):
            raise BaselineEnrollmentError("Duplicate event IDs are not allowed.")

        benign_failure_set = set(confirmed_benign_failure_ids or [])
        all_ids = list(dict.fromkeys([*event_ids, *benign_failure_set]))
        if len(benign_failure_set) != len(confirmed_benign_failure_ids or []):
            raise BaselineEnrollmentError("Duplicate confirmed benign failure IDs are not allowed.")

        rows = list(
            self.db.scalars(
                select(Event)
                .where(Event.user_id == user.id, Event.id.in_(all_ids))
                .order_by(Event.timestamp, Event.id)
            )
        )
        if len(rows) != len(all_ids):
            raise BaselineEnrollmentError("Every confirmed event must exist and belong to this user.")

        assessment_map = {
            row.event_id: row
            for row in self.db.scalars(select(RiskAssessment).where(RiskAssessment.event_id.in_(all_ids)))
        }

        invalid_flagged = [
            row for row in rows
            if row.id in assessment_map
            and (assessment_map[row.id].is_anomalous or assessment_map[row.id].decision != "NORMAL")
        ]
        if invalid_flagged:
            raise BaselineEnrollmentError("Failed or anomalous events cannot enroll or update a baseline.")

        # Blanket safeguard: failed events are rejected unless explicitly listed in
        # confirmed_benign_failure_ids for feature-specific failure/hour eligibility.
        unconfirmed_failures = [
            row for row in rows
            if not row.success and row.id not in benign_failure_set
        ]
        if unconfirmed_failures:
            raise BaselineEnrollmentError("Failed or anomalous events cannot enroll or update a baseline.")

        successful_rows = [row for row in rows if row.success]
        if not successful_rows:
            raise BaselineEnrollmentError("At least one confirmed successful event is required.")

        # Feature-specific baseline extraction:
        # 1. Successful device & location history -> ONLY successful confirmed-normal events
        #    with non-missing values (benign failed logins NEVER establish trusted devices/locations).
        devices = Counter(
            row.device_id
            for row in successful_rows
            if not is_missing_context_value(row.device_id)
        )
        locations = Counter(
            (row.city or row.country)
            for row in successful_rows
            if not is_missing_context_value(row.city or row.country)
        )

        # 2. Working-hour history -> all analyst-confirmed normal events (successful or confirmed benign failure)
        hours: Counter[int] = Counter()
        tz_source = "utc_fallback"
        for row in rows:
            local_hour, resolved_source = resolve_local_hour(row.timestamp, user_timezone=user_timezone)
            if local_hour is not None:
                hours[local_hour] += 1
            tz_source = resolved_source

        # 3. Event-type distribution -> successful confirmed-normal events
        types = Counter(row.event_type for row in successful_rows)

        # 4. Login failure statistics -> ONLY event_type == "login" across confirmed-normal
        #    successful logins + confirmed benign login failures (operation failures stay separate).
        login_rows = [row for row in rows if row.event_type.lower() == "login"]
        failed_login_rows = [row for row in login_rows if not row.success]
        login_count = len(login_rows)
        failed_login_count = len(failed_login_rows)
        if login_count == 0:
            failure_rate_status = "no_login_attempts"
            measured_failure_ratio: float | None = None
        elif login_count < MIN_LOGIN_FAILURE_SUPPORT:
            failure_rate_status = "insufficient_observations"
            measured_failure_ratio = None
        else:
            failure_rate_status = "measured"
            measured_failure_ratio = round(failed_login_count / login_count, 4)

        # 5. Non-login operation failures kept separate from auth failure rate
        non_login_failures = [row for row in rows if not row.success and row.event_type.lower() != "login"]
        op_failure_counts = Counter(row.event_type for row in non_login_failures)

        # 6. Session history only where source supplied an explicit session_id on successful events
        session_ids = [
            str(row.payload["session_id"])
            for row in successful_rows
            if isinstance(row.payload, dict) and row.payload.get("session_id")
        ]

        profile = {
            "event_count": len(successful_rows),
            "total_reviewed_events": len(rows),
            "event_type_counts": dict(sorted(types.items())),
            "event_type_rates": {key: value / len(successful_rows) for key, value in sorted(types.items())},
            "hour_counts_local": {str(key): value for key, value in sorted(hours.items())},
            "hour_counts_utc": {str(key): value for key, value in sorted(Counter(r.timestamp.astimezone(timezone.utc).hour for r in rows).items())},
            "timezone": user_timezone,
            "timezone_source": tz_source,
            "first_event_at": rows[0].timestamp.isoformat(),
            "last_event_at": rows[-1].timestamp.isoformat(),
            "device_counts": dict(sorted(devices.items())),
            "location_counts": dict(sorted(locations.items())),
            "login_failure_stats": {
                "status": failure_rate_status,
                "login_attempts": login_count,
                "failed_logins": failed_login_count,
                "minimum_support": MIN_LOGIN_FAILURE_SUPPORT,
                "measured_rate": measured_failure_ratio,
            },
            "operation_failure_stats": {
                "failed_operations": len(non_login_failures),
                "by_event_type": dict(sorted(op_failure_counts.items())),
            },
            "session_baseline_stats": {
                "supported_session_events": len(session_ids),
            },
            "confirmed_benign_failure_ids": [str(row.id) for row in rows if not row.success],
            "enrollment_policy": "feature_specific_confirmed_normal_v2",
        }
        baseline = self.db.scalar(select(BehaviorBaseline).where(BehaviorBaseline.user_id == user.id).with_for_update())
        drift = 0.0
        if baseline is None:
            baseline = BehaviorBaseline(user_id=user.id)
            self.db.add(baseline)
            self.db.flush()
        else:
            previous_devices = set(baseline.known_devices)
            new_devices = set(devices) - previous_devices
            device_drift = len(new_devices) / max(1, len(previous_devices | set(devices)))
            previous_locations = set(baseline.known_locations)
            new_locations = set(locations) - previous_locations
            location_drift = len(new_locations) / max(1, len(previous_locations | set(locations)))
            prior_rates = baseline.profile.get("event_type_rates", {})
            new_rates = profile["event_type_rates"]
            event_types = set(prior_rates) | set(new_rates)
            event_drift = 0.5 * sum(abs(prior_rates.get(key, 0.0) - new_rates.get(key, 0.0)) for key in event_types)
            drift = max(device_drift, location_drift, event_drift)
        version = baseline.baseline_version if baseline.profile else 1
        if baseline.profile:
            version += 1
        baseline.known_devices = list(devices)
        baseline.known_locations = list(locations)
        baseline.usual_hours = list(hours)
        baseline.average_failed_login_ratio = float(measured_failure_ratio) if measured_failure_ratio is not None else 0.0
        baseline.average_location_anomaly = 0.0
        baseline.event_count = len(successful_rows)
        baseline.baseline_version = version
        baseline.profile = profile
        baseline.maturity = "mature" if len(successful_rows) >= settings.baseline_min_events else "insufficient_history"
        self.db.add(
            BehaviorBaselineVersion(
                baseline_id=baseline.id,
                version=version,
                profile=profile,
                source_event_ids=[str(row.id) for row in rows],
                change_reason=reason,
            )
        )

        pending_jobs = self.db.scalars(
            select(EventAnalysisJob)
            .join(Event, Event.id == EventAnalysisJob.event_id)
            .where(
                Event.user_id == user.id,
                EventAnalysisJob.status.in_(("pending_baseline", "queued", "excluded")),
            )
            .with_for_update()
        ).all()
        for job in pending_jobs:
            status, status_reason = classify_event_job(baseline, job.event.timestamp, settings.baseline_min_events)
            job.status = status
            job.status_reason = status_reason
            if status == "queued":
                job.available_at = datetime.now(timezone.utc)
        self.db.flush()
        return baseline, drift
