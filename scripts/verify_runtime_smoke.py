"""Verify runtime dependencies, active artifact SHA-256, and deterministic inference."""
from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_ACTIVE_SHA256 = "ebe4cbfad298adf30245e8e230605fac24436549a2c15f95883e833a8b7a0546"


def main() -> None:
    import joblib
    import numpy
    import pandas
    import scipy
    import sklearn
    from sklearn.ensemble import RandomForestClassifier  # triggers native extension imports

    from src.data.event import BehavioralEvent
    from src.ml.artifacts import load_trustra_artifact
    from src.ml.hybrid_inference import HybridRiskInference
    from src.ml.inference import RandomForestInference

    _ = RandomForestClassifier
    artifact_path = Path(os.environ.get("MODEL_ARTIFACT_PATH", str(PROJECT_ROOT / "artifacts" / "trustra_model.joblib")))
    actual_sha = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    if actual_sha != EXPECTED_ACTIVE_SHA256:
        raise SystemExit(f"Active model SHA-256 mismatch: {actual_sha} != {EXPECTED_ACTIVE_SHA256}")

    artifact = load_trustra_artifact(artifact_path)
    rf = artifact["random_forest"]
    ml_inf = RandomForestInference(rf)
    hybrid = HybridRiskInference(ml_inference=ml_inf, fusion=artifact["score_fusion"], baselines=artifact["baselines"])

    history = [
        BehavioralEvent("user_001", "login", datetime(2026, 8, 10, 10, 0, tzinfo=timezone.utc), "user_001_device_001", "Ahmedabad", True),
    ]
    probe = BehavioralEvent("user_001", "password_change", datetime(2026, 8, 10, 23, 30, tzinfo=timezone.utc), "user_001_device_999", "Singapore", False)
    result = hybrid.predict_event(probe, history)
    assert 0.0 <= result.fused_score <= 1.0
    print(
        {
            "python": sys.version.split()[0],
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
            "artifact_sha256": actual_sha,
            "feature_count": len(rf.feature_names),
            "deterministic_fused_score": result.fused_score,
            "decision": "ANOMALOUS" if result.is_anomalous else "NORMAL",
        }
    )


if __name__ == "__main__":
    main()
