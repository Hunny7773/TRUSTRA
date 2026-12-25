"""Packaging, runtime dependency, and rolling-window feature stability tests."""
from __future__ import annotations

import importlib
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from scripts.run_v3_1_distribution_audit import compute_experimental_feature_variants


def test_pyproject_declares_all_runtime_and_ml_dependencies():
    data = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(data["project"]["dependencies"]).lower()
    for pkg in (
        "fastapi",
        "uvicorn",
        "sqlalchemy",
        "alembic",
        "psycopg",
        "pydantic-settings",
        "argon2-cffi",
        "email-validator",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "joblib",
        "tzdata",
    ):
        assert pkg in deps, f"Missing required runtime dependency in pyproject.toml: {pkg}"


def test_core_runtime_and_timezone_imports():
    for mod in (
        "apps.api.main",
        "src.worker.analysis_worker",
        "src.detection.sequence_engine",
        "src.db.services.baseline_service",
        "src.db.services.analysis_service",
    ):
        assert importlib.import_module(mod) is not None
    assert ZoneInfo("America/New_York").key == "America/New_York"


def test_rolling_and_decay_feature_variants_exclude_current_event():
    df = pd.DataFrame([
        {
            "event_id": "e1",
            "user_id": "u1",
            "timestamp": "2026-07-01T10:00:00+00:00",
            "event_type": "login",
            "device_id": "d1",
            "location": "London",
            "success": True,
            "is_anomalous": 0,
            "failed_login_ratio": 0.0,
            "new_device": 0,
            "unusual_hour": 0,
            "location_anomaly": 0.0,
            "sensitive_resource_access": 0,
            "time_since_previous_event": 0.0,
            "recent_event_count": 0,
            "device_frequency": 0.0,
            "location_frequency": 0.0,
        },
        {
            "event_id": "e2",
            "user_id": "u1",
            "timestamp": "2026-07-25T10:00:00+00:00",
            "event_type": "login",
            "device_id": "d1",
            "location": "London",
            "success": False,
            "is_anomalous": 0,
            "failed_login_ratio": 0.0,
            "new_device": 0,
            "unusual_hour": 0,
            "location_anomaly": 0.0,
            "sensitive_resource_access": 0,
            "time_since_previous_event": 34560.0,
            "recent_event_count": 0,
            "device_frequency": 1.0,
            "location_frequency": 1.0,
        },
    ])
    variants = compute_experimental_feature_variants(df)
    # In 14d rolling window, e1 (24 days earlier) has expired before e2; e2 itself is excluded!
    assert variants["B_rolling_14d"].iloc[1]["device_frequency"] == 0.0
    assert variants["B_rolling_14d"].iloc[1]["failed_login_ratio"] == 0.0
    # Log transform preserves ordering without future leakage
    assert variants["E_log_counts"].iloc[1]["time_since_previous_event"] > 0.0
