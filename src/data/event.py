"""
TRUSTRA - Behavioral Event Model

Defines the structure of an individual behavioral/security event.
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class BehavioralEvent:
    """Represents a single observable user behavior."""

    user_id: str
    event_type: str
    timestamp: datetime

    device_id: str | None = None
    ip_address: str | None = None
    location: str | None = None

    success: bool = True
    resource: str | None = None