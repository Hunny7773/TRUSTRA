from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.features.baseline import UserBehaviorBaseline
from src.ml.inference import RandomForestInference
from src.ml.random_forest_baseline import RandomForestBaseline
from src.ml.score_fusion import ScoreFusion


ARTIFACT_SCHEMA_VERSION = "1.0"


REQUIRED_KEYS = {
    "schema_version",
    "created_at",
    "random_forest",
    "rf_threshold",
    "score_fusion",
    "baselines",
}


def save_trustra_artifact(
    path: str | Path,
    *,
    random_forest: RandomForestBaseline,
    score_fusion: ScoreFusion,
    baselines: dict[str, UserBehaviorBaseline],
) -> Path:
    """
    Save all state required for TRUSTRA hybrid inference.

    Saved state:
        - trained Random Forest + preprocessing
        - frozen RF threshold
        - fitted score normalizers
        - frozen fusion configuration
        - training-derived user baselines
    """

    if not isinstance(
        random_forest,
        RandomForestBaseline,
    ):
        raise TypeError(
            "random_forest must be a RandomForestBaseline instance."
        )

    if not getattr(
        random_forest,
        "_is_fitted",
        False,
    ):
        raise RuntimeError(
            "Random Forest must be fitted before saving."
        )

    if random_forest.threshold is None:
        raise RuntimeError(
            "Random Forest threshold must be selected before saving."
        )

    if not isinstance(
        score_fusion,
        ScoreFusion,
    ):
        raise TypeError(
            "score_fusion must be a ScoreFusion instance."
        )

    if not score_fusion.is_fitted:
        raise RuntimeError(
            "ScoreFusion normalizers must be fitted before saving."
        )

    if not score_fusion.is_configured:
        raise RuntimeError(
            "ScoreFusion configuration must be frozen before saving."
        )

    if not baselines:
        raise ValueError(
            "At least one user baseline is required."
        )

    for user_id, baseline in baselines.items():
        if not isinstance(
            user_id,
            str,
        ):
            raise TypeError(
                "Baseline keys must be strings."
            )

        if not isinstance(
            baseline,
            UserBehaviorBaseline,
        ):
            raise TypeError(
                f"Baseline for '{user_id}' has invalid type."
            )

        if baseline.user_id != user_id:
            raise ValueError(
                f"Baseline key '{user_id}' does not match "
                f"baseline.user_id '{baseline.user_id}'."
            )

    destination = Path(path)

    if destination.suffix != ".joblib":
        raise ValueError(
            "Artifact path must use the .joblib extension."
        )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "random_forest": random_forest,
        "rf_threshold": float(
            random_forest.threshold
        ),
        "score_fusion": score_fusion,
        "baselines": dict(baselines),
    }

    joblib.dump(
        artifact,
        destination,
        compress=3,
    )

    return destination


def load_trustra_artifact(
    path: str | Path,
) -> dict[str, Any]:
    """
    Load and validate a TRUSTRA artifact.

    Warning:
        joblib uses Python serialization. Only load artifacts
        from trusted sources.
    """

    source = Path(path)

    if not source.exists():
        raise FileNotFoundError(
            f"Artifact not found: {source}"
        )

    artifact = joblib.load(source)

    if not isinstance(
        artifact,
        dict,
    ):
        raise ValueError(
            "Invalid TRUSTRA artifact format."
        )

    missing = REQUIRED_KEYS - set(
        artifact.keys()
    )

    if missing:
        raise ValueError(
            "Artifact is missing required keys: "
            + ", ".join(sorted(missing))
        )

    if artifact["schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported artifact schema version: "
            f"{artifact['schema_version']}"
        )

    random_forest = artifact["random_forest"]

    if not isinstance(
        random_forest,
        RandomForestBaseline,
    ):
        raise ValueError(
            "Artifact Random Forest has invalid type."
        )

    score_fusion = artifact["score_fusion"]

    if not isinstance(
        score_fusion,
        ScoreFusion,
    ):
        raise ValueError(
            "Artifact ScoreFusion has invalid type."
        )

    baselines = artifact["baselines"]

    if not isinstance(
        baselines,
        dict,
    ) or not baselines:
        raise ValueError(
            "Artifact baselines are invalid or empty."
        )

    if random_forest.threshold is None:
        raise ValueError(
            "Artifact Random Forest has no frozen threshold."
        )

    if not score_fusion.is_fitted:
        raise ValueError(
            "Artifact ScoreFusion normalizers are not fitted."
        )

    if not score_fusion.is_configured:
        raise ValueError(
            "Artifact ScoreFusion configuration is not frozen."
        )

    if float(
        artifact["rf_threshold"]
    ) != float(
        random_forest.threshold
    ):
        raise ValueError(
            "Stored RF threshold does not match "
            "the Random Forest threshold."
        )

    return artifact


def load_hybrid_inference(
    path: str | Path,
) -> Any:
    """
    Load a saved TRUSTRA artifact and reconstruct
    the ready-to-use hybrid inference engine.
    """

    artifact = load_trustra_artifact(
        path
    )

    ml_inference = RandomForestInference(
        artifact["random_forest"]
    )

    return (
        ml_inference,
        artifact["score_fusion"],
        artifact["baselines"],
    )