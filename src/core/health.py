"""
TRUSTRA - System Health

Basic health information for the TRUSTRA engine.
"""

from src.core.config import settings


def get_health_status() -> dict[str, str]:
    """Return the current application health status."""

    return {
        "status": "healthy",
        "project": settings.project_name,
        "version": settings.version,
        "environment": settings.environment,
    }