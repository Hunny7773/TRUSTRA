from datetime import datetime

from src.data.event import BehavioralEvent


def test_behavioral_event_creation():
    event = BehavioralEvent(
        user_id="user_001",
        event_type="login",
        timestamp=datetime.now(),
        device_id="device_123",
        location="Ahmedabad",
        success=True,
    )

    assert event.user_id == "user_001"
    assert event.event_type == "login"
    assert event.success is True