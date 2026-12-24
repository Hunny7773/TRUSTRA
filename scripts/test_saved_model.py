from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.artifacts import load_hybrid_inference, load_trustra_artifact


ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "trustra_model.joblib"


def main() -> None:
    artifact = load_trustra_artifact(ARTIFACT_PATH)
    inference, fusion, baselines = load_hybrid_inference(ARTIFACT_PATH)

    print("TRUSTRA artifact loaded successfully.")
    print(f"Artifact schema: {artifact['schema_version']}")
    print(f"Created at: {artifact['created_at']}")
    print(f"Random Forest threshold: {inference.model.threshold:.2f}")
    print(f"Fusion weights: {dict(fusion.config.weights)}")
    print(f"Fusion threshold: {fusion.config.threshold:.2f}")
    print(f"User baselines: {len(baselines)}")


if __name__ == "__main__":
    main()
