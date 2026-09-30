from dataclasses import dataclass


@dataclass(frozen=True)
class BehavioralFeatures:
    """
    Numerical behavioral signals used by TRUSTRA.

    The features describe the current event in the context
    of the user's previous behavioral history.
    """

    failed_login_ratio: float = 0.0
    new_device: int = 0
    unusual_hour: int = 0
    location_anomaly: float = 0.0
    sensitive_resource_access: int = 0

    # New behavioral signals for ML feature engineering.
    time_since_previous_event: float = 0.0
    recent_event_count: int = 0
    device_frequency: float = 0.0
    location_frequency: float = 0.0

    def as_dict(self) -> dict[str, float | int]:
        """Return the feature vector as a dictionary."""

        return {
            "failed_login_ratio": self.failed_login_ratio,
            "new_device": self.new_device,
            "unusual_hour": self.unusual_hour,
            "location_anomaly": self.location_anomaly,
            "sensitive_resource_access": self.sensitive_resource_access,
            "time_since_previous_event": self.time_since_previous_event,
            "recent_event_count": self.recent_event_count,
            "device_frequency": self.device_frequency,
            "location_frequency": self.location_frequency,
        }