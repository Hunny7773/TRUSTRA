from collections import Counter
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
        rows = list(self.db.scalars(select(Event).where(Event.user_id == user.id, Event.id.in_(event_ids)).order_by(Event.timestamp)))
        if len(rows) != len(event_ids):
            raise BaselineEnrollmentError("Every confirmed event must exist and belong to this user.")
        assessment_map = {row.event_id: row for row in self.db.scalars(select(RiskAssessment).where(RiskAssessment.event_id.in_(event_ids)))}
        invalid = [
            row for row in rows
            if not row.success or (
                row.id in assessment_map
                and (assessment_map[row.id].is_anomalous or assessment_map[row.id].decision != "NORMAL")
            )
        ]
        if invalid:
            raise BaselineEnrollmentError("Failed or anomalous events cannot enroll or update a baseline.")
        devices = Counter(row.device_id for row in rows if row.device_id)
        locations = Counter(row.city or row.country for row in rows if row.city or row.country)
        hours = Counter(row.timestamp.astimezone(timezone.utc).hour for row in rows)
        types = Counter(row.event_type for row in rows)
        profile = {
            "event_count": len(rows),
            "event_type_counts": dict(sorted(types.items())),
            "event_type_rates": {key: value / len(rows) for key, value in sorted(types.items())},
            "hour_counts_utc": {str(key): value for key, value in sorted(hours.items())},
            "first_event_at": rows[0].timestamp.isoformat(),
            "last_event_at": rows[-1].timestamp.isoformat(),
            "device_counts": dict(sorted(devices.items())),
            "location_counts": dict(sorted(locations.items())),
            "enrollment_policy": "explicit_confirmed_successful_events_v1",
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
        baseline.average_failed_login_ratio = 0.0
        baseline.average_location_anomaly = 0.0
        baseline.event_count = len(rows)
        baseline.baseline_version = version
        baseline.profile = profile
        baseline.maturity = "mature" if len(rows) >= settings.baseline_min_events else "insufficient_history"
        self.db.add(BehaviorBaselineVersion(baseline_id=baseline.id, version=version, profile=profile, source_event_ids=[str(row.id) for row in rows], change_reason=reason))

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
