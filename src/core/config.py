"""
TRUSTRA - Core Configuration

Central configuration for the TRUSTRA threat and identity risk engine.
"""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Application-wide configuration."""

    project_name: str = "TRUSTRA"
    version: str = "0.1.0"
    environment: str = "development"

    # Risk engine
    risk_threshold: float = 0.70
    high_risk_threshold: float = 0.85

    # Paths
    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    model_dir: Path = PROJECT_ROOT / "models"


settings = Settings()