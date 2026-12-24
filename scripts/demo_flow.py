"""Create and analyze a clearly labeled demo event through the local API.

This script only creates records and updates its own event's alert. It never
deletes or resets data. It refuses to reuse a non-demo account named user_001.
"""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
from uuid import uuid4

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.config import settings

API = os.environ.get("TRUSTRA_API_URL", "http://127.0.0.1:8000")
USER_ID = "user_001"  # Baseline included in the checked-in demo model artifact.


def main() -> None:
    ingestion_key = settings.ingestion_api_key.get_secret_value()
    if not ingestion_key:
        raise SystemExit("Configure INGESTION_API_KEY in the API environment before running the demo.")
    with httpx.Client(base_url=API, timeout=30) as client:
        user = client.get(f"/users/{USER_ID}")
        if user.status_code == 404:
            created = client.post("/users", json={"external_id": USER_ID, "name": "TRUSTRA Demo"})
            created.raise_for_status()
        else:
            user.raise_for_status()
            if user.json()["name"] != "TRUSTRA Demo":
                raise SystemExit("Refusing to add demo data: user_001 exists and is not labeled TRUSTRA Demo.")

        stamp = (datetime.now(timezone.utc) + timedelta(days=1)).replace(hour=3, minute=15, second=0, microsecond=0)
        run_id = uuid4().hex
        headers = {"X-TRUSTRA-Ingestion-Key": ingestion_key}
        prior = client.post("/events", headers=headers, json={
            "user_external_id": USER_ID, "external_event_id": f"demo-history-{run_id}",
            "source": "demo", "event_type": "login", "timestamp": (stamp - timedelta(minutes=10)).isoformat(),
            "device_id": "device_001", "city": "Ahmedabad", "success": True,
        })
        prior.raise_for_status()
        event = client.post("/events", headers=headers, json={
            "user_external_id": USER_ID, "external_event_id": f"demo-risk-{run_id}",
            "source": "demo", "event_type": "password_change", "timestamp": stamp.isoformat(),
            "device_id": "demo-unrecognized-device", "city": "Tokyo", "success": False,
        })
        event.raise_for_status()
        analysis = client.post(f"/events/{event.json()['id']}/analyze")
        analysis.raise_for_status()
        print("Event:", event.json())
        print("Assessment:", analysis.json())
        alerts = client.get("/alerts", params={"status": "open"})
        alerts.raise_for_status()
        matches = [item for item in alerts.json() if item["event_type"] == "password_change" and item["user_id"] == USER_ID]
        if not matches:
            raise SystemExit("The model classified the demo event as normal; no alert was created.")
        alert = matches[0]
        ack = client.patch(f"/alerts/{alert['id']}", json={"status": "acknowledged"})
        ack.raise_for_status()
        resolved = client.patch(f"/alerts/{alert['id']}", json={"status": "resolved"})
        resolved.raise_for_status()
        print("Resolved alert:", resolved.json())


if __name__ == "__main__":
    main()
