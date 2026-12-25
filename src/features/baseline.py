from dataclasses import dataclass, field

from src.features.behavioral_features import BehavioralFeatures
from src.features.extractor import is_missing_context_value


@dataclass
class UserBehaviorBaseline:
    """
    Represents the learned normal behavioral profile of a user.
    """

    user_id: str

    average_failed_login_ratio: float = 0.0
    average_location_anomaly: float = 0.0

    known_devices: set[str] = field(default_factory=set)
    known_locations: set[str] = field(default_factory=set)

    usual_hours: set[int] = field(default_factory=set)
    event_type_rates: dict[str, float] = field(default_factory=dict)

    def update(
        self,
        features: BehavioralFeatures,
        device_id: str | None = None,
        location: str | None = None,
        hour: int | None = None,
    ) -> None:
        """Update the baseline using observed normal behavior."""

        self.average_failed_login_ratio = (
            self.average_failed_login_ratio
            + features.failed_login_ratio
        ) / 2

        self.average_location_anomaly = (
            self.average_location_anomaly
            + features.location_anomaly
        ) / 2

        if device_id:
            self.known_devices.add(device_id)

        if location:
            self.known_locations.add(location)

        if hour is not None:
            self.usual_hours.add(hour)

    def deviation_score(
        self,
        features: BehavioralFeatures,
        device_id: str | None = None,
        location: str | None = None,
        hour: int | None = None,
        event_type: str | None = None,
    ) -> float:
        """
        Calculate how far current behavior deviates from the baseline.
        """

        deviations: list[float] = []

        if features.failed_login_ratio > self.average_failed_login_ratio:
            deviations.append(
                features.failed_login_ratio
                - self.average_failed_login_ratio
            )

        if device_id and not is_missing_context_value(device_id) and self.known_devices and device_id not in self.known_devices:
            deviations.append(1.0)

        if location and not is_missing_context_value(location) and self.known_locations and location not in self.known_locations:
            deviations.append(1.0)

        if hour is not None and self.usual_hours:
            if hour not in self.usual_hours:
                deviations.append(1.0)

        event_type_rates = getattr(self, "event_type_rates", {})
        if event_type and event_type_rates and event_type not in event_type_rates:
            deviations.append(1.0)

        if not deviations:
            return 0.0

        return min(sum(deviations) / len(deviations), 1.0)
