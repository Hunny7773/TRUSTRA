from dataclasses import dataclass
from datetime import datetime


@dataclass
class BehavioralEvent:
    """
    Represents a single behavioral event observed by TRUSTRA.
    """

    user_id: str
    event_type: str
    timestamp: datetime
    device_id: str
    location: str
    success: bool

    def __post_init__(self) -> None:
        if not self.user_id:
            raise ValueError("user_id cannot be empty")

        if not self.event_type:
            raise ValueError("event_type cannot be empty")

        if not self.device_id:
            raise ValueError("device_id cannot be empty")

        if not self.location:
            raise ValueError("location cannot be empty")