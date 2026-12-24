from datetime import datetime, timezone

from src.db.models.baseline import BehaviorBaseline


def classify_event_job(
    baseline: BehaviorBaseline | None,
    event_timestamp: datetime,
    minimum_events: int,
) -> tuple[str, str | None]:
    if baseline is None:
        return "pending_baseline", "Waiting for an analyst-approved baseline."
    if baseline.maturity != "mature":
        return "pending_baseline", f"Baseline has {baseline.event_count} of {minimum_events} required enrollment events."

    try:
        source_end = datetime.fromisoformat(baseline.profile["last_event_at"])
    except (KeyError, TypeError, ValueError):
        return "pending_baseline", "The confirmed baseline is missing a valid source-event boundary."
    if source_end.tzinfo is None or source_end.utcoffset() is None:
        source_end = source_end.replace(tzinfo=timezone.utc)

    if event_timestamp <= source_end:
        return "excluded", "Event is at or before the latest baseline source event."
    return "queued", None
