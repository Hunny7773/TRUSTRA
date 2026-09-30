from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ml.artifacts import save_trustra_artifact
from src.ml.hybrid_training import train_hybrid_model


TRAIN_PATH = Path(
    "data/processed/train.csv"
)

VALIDATION_PATH = Path(
    "data/processed/validation.csv"
)

ARTIFACT_PATH = Path(
    "artifacts/trustra_model.joblib"
)


def main() -> None:
    print("=" * 90)
    print("TRUSTRA HYBRID MODEL TRAINING")
    print("=" * 90)

    # ---------------------------------------------------------
    # 1. Validate input files
    # ---------------------------------------------------------
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation dataset not found: {VALIDATION_PATH}"
        )

    # ---------------------------------------------------------
    # 2. Load TRAIN + VALIDATION only
    # ---------------------------------------------------------
    training = pd.read_csv(
        TRAIN_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    print("\nDataset sizes:")
    print(
        f"TRAIN      : {len(training)} rows"
    )
    print(
        f"VALIDATION : {len(validation)} rows"
    )
    print(
        "TEST       : not loaded"
    )

    # ---------------------------------------------------------
    # 3. Train + validate hybrid model
    # ---------------------------------------------------------
    print("\nTraining hybrid model...")

    result = train_hybrid_model(
        training,
        validation,
        weight_step=0.05,
    )

    # ---------------------------------------------------------
    # 4. Display frozen configuration
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("FROZEN TRUSTRA CONFIGURATION")
    print("=" * 90)

    print(
        f"RF threshold      : "
        f"{result.random_forest.threshold:.2f}"
    )

    print(
        "Fusion weights     : "
        f"{dict(result.score_fusion.config.weights)}"
    )

    print(
        f"Fusion threshold   : "
        f"{result.score_fusion.config.threshold:.2f}"
    )

    print(
        f"User baselines     : "
        f"{len(result.baselines)}"
    )

    # ---------------------------------------------------------
    # 5. Validation metrics
    # ---------------------------------------------------------
    print("\n" + "=" * 90)
    print("VALIDATION METRICS")
    print("=" * 90)

    print(
        f"F1                : "
        f"{result.validation_f1:.4f}"
    )

    print(
        f"Precision          : "
        f"{result.validation_precision:.4f}"
    )

    print(
        f"Recall             : "
        f"{result.validation_recall:.4f}"
    )

    print(
        f"ROC-AUC            : "
        f"{result.validation_roc_auc:.4f}"
    )

    print(
        f"PR-AUC             : "
        f"{result.validation_pr_auc:.4f}"
    )

    # ---------------------------------------------------------
    # 6. Save exact trained artifact
    # ---------------------------------------------------------
    print("\nSaving TRUSTRA artifact...")

    artifact_path = save_trustra_artifact(
        ARTIFACT_PATH,
        random_forest=result.random_forest,
        score_fusion=result.score_fusion,
        baselines=dict(result.baselines),
    )

    print("\n" + "=" * 90)
    print("TRAINING COMPLETE")
    print("=" * 90)

    print(
        f"Artifact: {artifact_path}"
    )

    print(
        f"Artifact size: "
        f"{artifact_path.stat().st_size / 1024 / 1024:.2f} MB"
    )

    print(
        "\nThe saved artifact contains the trained "
        "Random Forest, frozen fusion configuration, "
        "and training-derived behavioral baselines."
    )

    print(
        "\nTEST data was not loaded or used "
        "for model/configuration selection."
    )


if __name__ == "__main__":
    main()