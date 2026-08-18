from src.core.config import settings
from src.core.health import get_health_status


def test_settings():
    assert settings.project_name == "TRUSTRA"
    assert settings.version == "0.1.0"


def test_health_status():
    health = get_health_status()

    assert health["status"] == "healthy"
    assert health["project"] == "TRUSTRA"