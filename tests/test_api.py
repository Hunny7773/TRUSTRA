from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from apps.api import main
from src.features.baseline import UserBehaviorBaseline
from src.ml.artifacts import save_trustra_artifact
from src.ml.random_forest_baseline import RandomForestBaseline
from src.ml.score_fusion import ScoreFusion
from src.db.database import SessionLocal
from src.db.models.user_account import UserAccount
from src.db.models.user import User
from src.db.models.baseline import BehaviorBaseline
from src.security.auth import hash_password


def make_training_dataframe() -> pd.DataFrame:
    rows = []

    for i in range(30):
        rows.append(
            {
                "user_id": "user_001",
                "event_type": (
                    "login"
                    if i % 2 == 0
                    else "file_access"
                ),
                "timestamp": (
                    datetime(
                        2026,
                        8,
                        1,
                        10,
                        0,
                        tzinfo=timezone.utc,
                    )
                    + timedelta(hours=i)
                ),
                "device_id": "device_001",
                "location": "Ahmedabad",
                "success": True,
                "failed_login_ratio": 0.0,
                "new_device": 0,
                "unusual_hour": 0,
                "location_anomaly": 0.0,
                "sensitive_resource_access": (
                    1 if i % 2 else 0
                ),
                "time_since_previous_event": 60.0,
                "recent_event_count": 1,
                "device_frequency": 1.0,
                "location_frequency": 1.0,
                "is_anomalous": int(
                    i % 5 == 0
                ),
            }
        )

    return pd.DataFrame(rows)


def create_test_artifact(
    path: Path,
) -> None:
    training = make_training_dataframe()

    model = RandomForestBaseline(
        n_estimators=20,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )

    model.fit(training)
    model.threshold = 0.43

    fusion = ScoreFusion(
        model_names=[
            "random_forest",
            "behavioral_risk",
        ]
    )

    reference = [
        i / 49
        for i in range(50)
    ]

    fusion.fit_normalizers(
        {
            "random_forest": reference,
            "behavioral_risk": reference,
        }
    )

    fusion.set_config(
        weights={
            "random_forest": 0.95,
            "behavioral_risk": 0.05,
        },
        threshold=0.90,
    )

    baselines = {
        "user_001": UserBehaviorBaseline(
            user_id="user_001",
            known_devices={"device_001"},
            known_locations={"Ahmedabad"},
            usual_hours={10},
        )
    }

    save_trustra_artifact(
        path,
        random_forest=model,
        score_fusion=fusion,
        baselines=baselines,
    )


@pytest.fixture
def api_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    artifact_path = (
        tmp_path
        / "trustra_model.joblib"
    )

    create_test_artifact(
        artifact_path
    )

    monkeypatch.setattr(
        main,
        "ARTIFACT_PATH",
        artifact_path,
    )

    email = f"api-test-{id(artifact_path)}@example.com"
    with SessionLocal() as db:
        account = UserAccount(email=email, password_hash=hash_password("api-test-password-123"), role="analyst")
        db.add(account)
        db.query(User).filter_by(external_id="user_001").delete()
        monitored_user = User(external_id="user_001", name="API baseline test user")
        db.add(monitored_user)
        db.flush()
        db.add(BehaviorBaseline(
            user_id=monitored_user.id,
            known_devices=["device_001"],
            known_locations=["Ahmedabad"],
            usual_hours=[10],
            event_count=30,
            baseline_version=1,
            maturity="mature",
            profile={"last_event_at": "2026-08-10T09:00:00+00:00", "event_type_rates": {"login": 0.8, "file_access": 0.2}},
        ))
        db.commit()
        account_id = account.id

    try:
        with TestClient(main.app) as client:
            token = client.post("/auth/login", json={"email": email, "password": "api-test-password-123"}).json()["access_token"]
            client.headers.update({"Authorization": f"Bearer {token}"})
            yield client
    finally:
        with SessionLocal() as db:
            db.query(UserAccount).filter_by(id=account_id).delete()
            db.query(User).filter_by(external_id="user_001").delete()
            db.commit()


def valid_payload() -> dict:
    return {
        "event": {
            "user_id": "user_001",
            "event_type": "password_change",
            "timestamp": (
                "2026-08-10T10:30:00+00:00"
            ),
            "device_id": "device_001",
            "location": "Ahmedabad",
            "success": True,
        },
        "history": [
            {
                "user_id": "user_001",
                "event_type": "login",
                "timestamp": (
                    "2026-08-10T10:00:00+00:00"
                ),
                "device_id": "device_001",
                "location": "Ahmedabad",
                "success": True,
            },
            {
                "user_id": "user_001",
                "event_type": "file_access",
                "timestamp": (
                    "2026-08-10T10:15:00+00:00"
                ),
                "device_id": "device_001",
                "location": "Ahmedabad",
                "success": True,
            },
        ],
    }


def test_cors_allows_local_vite_fallback_port():
    with TestClient(main.app) as client:
        response = client.options(
            "/auth/login",
            headers={
                "Origin": "http://127.0.0.1:5175",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://127.0.0.1:5175"
    denied = client.options(
        "/auth/login",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert denied.status_code == 400
    assert "access-control-allow-origin" not in denied.headers


def test_health_reports_loaded_model(
    api_client,
):
    response = api_client.get(
        "/health"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "ok"
    assert body["service"] == "trustra-api"
    assert body["model_loaded"] is True
    assert body["database_ready"] is True
    assert body["schema_ready"] is True
    assert body["ingestion_ready"] is True


def test_model_reports_loaded_configuration(
    api_client,
):
    response = api_client.get(
        "/model"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "ready"
    assert body["model_loaded"] is True

    assert (
        body["random_forest"]["threshold"]
        == 0.43
    )

    assert (
        body["random_forest"]["n_estimators"]
        == 20
    )

    assert (
        body["fusion"]["weights"]
        == {
            "random_forest": 0.95,
            "behavioral_risk": 0.05,
        }
    )

    assert (
        body["fusion"]["threshold"]
        == 0.90
    )

    assert body["baseline_users"] == 1


def test_risk_analyze_returns_hybrid_result(
    api_client,
):
    response = api_client.post(
        "/risk/analyze",
        json=valid_payload(),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["user_id"] == "user_001"
    assert body["event_type"] == "password_change"

    assert (
        0.0
        <= body["ml_anomaly_score"]
        <= 1.0
    )

    assert (
        0.0
        <= body["behavioral_score"]
        <= 1.0
    )

    assert (
        0.0
        <= body["behavioral_deviation"]
        <= 1.0
    )

    assert (
        0.0
        <= body["hybrid_score"]
        <= 1.0
    )

    assert body["threshold"] == 0.90

    assert isinstance(
        body["ml_anomalous"],
        bool,
    )

    assert isinstance(
        body["is_anomalous"],
        bool,
    )

    assert body["decision"] in {
        "NORMAL",
        "ANOMALOUS",
    }

    assert isinstance(
        body["reasons"],
        list,
    )

    assert body["reasons"]


def test_unknown_user_returns_404(
    api_client,
):
    payload = valid_payload()

    payload["event"]["user_id"] = (
        "unknown_user"
    )

    payload["history"][0]["user_id"] = (
        "unknown_user"
    )

    payload["history"][1]["user_id"] = (
        "unknown_user"
    )

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 404
    assert "Monitored user not found" in (
        response.json()["detail"]
    )


def test_future_history_event_is_rejected(
    api_client,
):
    payload = valid_payload()

    payload["history"][1]["timestamp"] = (
        "2026-08-10T10:45:00+00:00"
    )

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 422


def test_same_timestamp_history_event_is_rejected(
    api_client,
):
    payload = valid_payload()

    payload["history"][1]["timestamp"] = (
        "2026-08-10T10:30:00+00:00"
    )

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 422


def test_wrong_user_history_is_rejected(
    api_client,
):
    payload = valid_payload()

    payload["history"][0]["user_id"] = (
        "user_999"
    )

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 422


def test_timezone_less_timestamp_is_rejected(
    api_client,
):
    payload = valid_payload()

    payload["event"]["timestamp"] = (
        "2026-08-10T10:30:00"
    )

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 422


def test_unknown_fields_are_rejected(
    api_client,
):
    payload = valid_payload()

    payload["event"]["unexpected"] = (
        "not_allowed"
    )

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 422


def test_blank_user_id_is_rejected(
    api_client,
):
    payload = valid_payload()

    payload["event"]["user_id"] = "   "

    response = api_client.post(
        "/risk/analyze",
        json=payload,
    )

    assert response.status_code == 422
