from datetime import datetime

from src.data.event import BehavioralEvent
from src.features.extractor import extract_features


def test_feature_extraction():
    event = BehavioralEvent(
        user_id="user_001",
        event_type="login",
        timestamp=datetime.now(),
        device_id="device_123",
        location="Ahmedabad",
        success=False,
    )

    features = extract_features([event])

    assert features is not None