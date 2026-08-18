"""
TRUSTRA - Behavioral Features

Converts behavioral observations into numerical risk signals.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BehavioralFeatures:
    """Numerical behavioral signals used by the risk engine."""

    failed_login_ratio: float = 0.0
    new_device: int = 0
    unusual_hour: int = 0
    location_anomaly: float = 0.0
    sensitive_resource_access: int = 0

    def as_dict(self) -> dict[str, float | int]:
        """Return features in dictionary form."""

        return {
            "failed_login_ratio": self.failed_login_ratio,
            "new_device": self.new_device,
            "unusual_hour": self.unusual_hour,
            "location_anomaly": self.location_anomaly,
            "sensitive_resource_access": self.sensitive_resource_access,
        }