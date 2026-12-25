from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    project_name: str = "TRUSTRA"
    version: str = "0.1.0"
    environment: str = "development"
    analysis_mode: Literal["worker", "request_triggered"] = "worker"
    inline_analysis_timeout_seconds: float = 10.0
    admin_retry_max_batch: int = 10

    risk_threshold: float = 0.70
    high_risk_threshold: float = 0.85
    baseline_min_events: int = 20
    baseline_drift_threshold: float = 0.35
    baseline_approval_token: SecretStr = SecretStr("")
    ingestion_api_key: SecretStr = SecretStr("")

    data_dir: Path = PROJECT_ROOT / "data"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    model_dir: Path = PROJECT_ROOT / "models"
    model_artifact_path: Path = PROJECT_ROOT / "artifacts" / "trustra_model.joblib"

    database_url: SecretStr = SecretStr("")
    database_sslmode: str = ""
    database_pool_size: int = 5
    database_max_overflow: int = 5
    database_host: str = "localhost"
    database_port: int = 5432
    database_name: str = "trustra"
    database_user: str = "trustra_app"
    database_password: SecretStr = SecretStr("")
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174,"
        "http://localhost:5175,http://127.0.0.1:5175"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
