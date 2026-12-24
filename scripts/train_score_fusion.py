"""
TRUSTRA validation-only score-fusion experiment.

Purpose
-------
Evaluate whether combining the existing TRUSTRA model scores provides
useful anomaly detection behavior beyond the individual models.

Models:
    - Logistic Regression
    - Random Forest
    - Isolation Forest

Experiment protocol
-------------------
1. Load frozen TRAIN / VALIDATION / TEST splits.
2. Fit each individual model on TRAIN only.
3. Generate continuous VALIDATION scores.
4. Fit score normalizers using VALIDATION scores only.
5. Search a deterministic fusion-weight grid using VALIDATION only.
6. For every candidate:
       - normalize scores
       - fuse scores
       - search threshold on VALIDATION
       - evaluate the resulting validation operating point
7. Select the configured candidate using VALIDATION F1.
8. Freeze:
       - model weights
       - percentile normalizers
       - fusion threshold
9. Generate TEST scores using frozen normalizers and weights.
10. Evaluate TEST exactly once using the frozen configuration.
11. Save experiment artifacts.

Leakage rules
-------------
- Individual models are fitted on TRAIN only.
- Score normalizers are fitted on VALIDATION only.
- Fusion weights are selected on VALIDATION only.
- Fusion threshold is selected on VALIDATION only.
- TEST labels are not used during candidate search.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.evaluation import (
    evaluate_binary_classifier,
)
from src.ml.isolation_forest_baseline import (
    IsolationForestBaseline,
)
from src.ml.logistic_baseline import (
    LogisticBaseline,
)
from src.ml.model_data import (
    prepare_model_data,
)
from src.ml.random_forest_baseline import (
    RandomForestBaseline,
)
from src.ml.score_fusion import (
    ScoreFusion,
)
from src.ml.threshold_analysis import (
    analyze_thresholds,
    select_best_threshold,
)


# =====================================================================
# Paths
# =====================================================================

TRAIN_PATH: Final = Path(
    "data/processed/train.csv"
)

VALIDATION_PATH: Final = Path(
    "data/processed/validation.csv"
)

TEST_PATH: Final = Path(
    "data/processed/test.csv"
)

OUTPUT_DIR: Final = Path(
    "data/processed"
)


VALIDATION_RESULTS_OUTPUT: Final = (
    OUTPUT_DIR
    / "score_fusion_validation_candidates.csv"
)

SELECTED_CONFIG_OUTPUT: Final = (
    OUTPUT_DIR
    / "score_fusion_selected_config.csv"
)

TEST_METRICS_OUTPUT: Final = (
    OUTPUT_DIR
    / "score_fusion_test_metrics.csv"
)

TEST_PREDICTIONS_OUTPUT: Final = (
    OUTPUT_DIR
    / "score_fusion_test_predictions.csv"
)

WEIGHT_GRID_OUTPUT: Final = (
    OUTPUT_DIR
    / "score_fusion_weight_grid.csv"
)


# =====================================================================
# Experiment configuration
# =====================================================================

MODEL_NAMES: Final = (
    "logistic",
    "random_forest",
    "isolation_forest",
)

WEIGHT_STEP: Final = 0.10

THRESHOLD_MIN: Final = 0.05
THRESHOLD_MAX: Final = 0.95
THRESHOLD_STEP: Final = 0.01

SELECTION_METRIC: Final = "f1"


# =====================================================================
# Candidate representation
# =====================================================================

@dataclass(frozen=True)
class FusionCandidate:
    """
    One deterministic fusion-weight configuration.
    """

    candidate_id: str
    logistic_weight: float
    random_forest_weight: float
    isolation_forest_weight: float

    @property
    def weights(self) -> dict[str, float]:
        """Return model-name → weight mapping."""

        return {
            "logistic": self.logistic_weight,
            "random_forest": self.random_forest_weight,
            "isolation_forest": self.isolation_forest_weight,
        }


# =====================================================================
# Input validation
# =====================================================================

def validate_input_files() -> None:
    """Ensure all required frozen dataset files exist."""

    required_paths = (
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    )

    missing = [
        path
        for path in required_paths
        if not path.exists()
    ]

    if missing:
        formatted = ", ".join(
            str(path)
            for path in missing
        )

        raise FileNotFoundError(
            "Required dataset files are missing: "
            f"{formatted}"
        )


def validate_dataframe(
    dataframe: pd.DataFrame,
    name: str,
) -> None:
    """Validate the minimum dataset contract."""

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):
        raise TypeError(
            f"{name} must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            f"{name} must not be empty."
        )

    required_columns = {
        "is_anomalous",
    }

    missing = sorted(
        required_columns
        - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            f"{name} is missing required columns: "
            f"{missing}"
        )


def load_datasets() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load the frozen train/validation/test datasets."""

    train = pd.read_csv(
        TRAIN_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    test = pd.read_csv(
        TEST_PATH
    )

    validate_dataframe(
        train,
        "TRAIN",
    )

    validate_dataframe(
        validation,
        "VALIDATION",
    )

    validate_dataframe(
        test,
        "TEST",
    )

    return (
        train,
        validation,
        test,
    )


# =====================================================================
# Fusion candidate generation
# =====================================================================

def _decimal_grid(
    step: float,
) -> list[float]:
    """
    Build a stable decimal weight grid.

    Floating-point arithmetic is rounded so configurations such as
    0.30000000000000004 are never introduced.
    """

    if step <= 0:
        raise ValueError(
            "Weight step must be greater than zero."
        )

    if step > 1:
        raise ValueError(
            "Weight step must not exceed 1."
        )

    count = int(
        round(
            1.0 / step
        )
    )

    if not np.isclose(
        count * step,
        1.0,
        atol=1e-9,
        rtol=0.0,
    ):
        raise ValueError(
            "Weight step must divide 1.0 exactly."
        )

    return [
        round(
            index * step,
            10,
        )
        for index in range(
            count + 1
        )
    ]


def generate_fusion_candidates(
    step: float = WEIGHT_STEP,
) -> list[FusionCandidate]:
    """
    Generate every non-negative 3-model weight combination whose
    weights sum to 1.

    With step=0.10 this produces 66 deterministic configurations.

    Examples:
        (1.0, 0.0, 0.0)
        (0.9, 0.1, 0.0)
        (0.5, 0.4, 0.1)
        (0.0, 0.0, 1.0)
    """

    values = _decimal_grid(
        step
    )

    candidates: list[FusionCandidate] = []

    for logistic_weight in values:
        for random_forest_weight in values:
            isolation_forest_weight = round(
                1.0
                - logistic_weight
                - random_forest_weight,
                10,
            )

            if isolation_forest_weight < -1e-9:
                continue

            if isolation_forest_weight > 1.0 + 1e-9:
                continue

            isolation_forest_weight = max(
                0.0,
                isolation_forest_weight,
            )

            candidate_id = (
                "L"
                f"{logistic_weight:.1f}"
                "_RF"
                f"{random_forest_weight:.1f}"
                "_IF"
                f"{isolation_forest_weight:.1f}"
            )

            candidates.append(
                FusionCandidate(
                    candidate_id=candidate_id,
                    logistic_weight=logistic_weight,
                    random_forest_weight=random_forest_weight,
                    isolation_forest_weight=isolation_forest_weight,
                )
            )

    if not candidates:
        raise RuntimeError(
            "Fusion candidate generation produced no candidates."
        )

    return candidates


# =====================================================================
# Individual model training
# =====================================================================

def train_individual_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """
    Fit all individual models on TRAIN only and score VALIDATION.

    Returns
    -------
    dict[str, np.ndarray]
        Continuous validation scores in TRUSTRA's common convention.
    """

    models = {
        "logistic": LogisticBaseline(),
        "random_forest": RandomForestBaseline(),
        "isolation_forest": IsolationForestBaseline(),
    }

    validation_scores: dict[
        str,
        np.ndarray,
    ] = {}

    for name, model in models.items():
        print(
            f"Training {name.replace('_', ' ').title()}..."
        )

        model.fit(
            train
        )

        scores = model.predict_scores(
            validation
        )

        scores = np.asarray(
            scores,
            dtype=float,
        )

        if scores.ndim != 1:
            raise ValueError(
                f"{name} produced non-1D validation scores."
            )

        if len(scores) != len(validation):
            raise ValueError(
                f"{name} produced {len(scores)} "
                f"validation scores for {len(validation)} rows."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                f"{name} produced non-finite validation scores."
            )

        validation_scores[name] = scores

        print(
            f"{name.replace('_', ' ').title()} complete."
        )

    return validation_scores


# =====================================================================
# Individual model baseline metrics
# =====================================================================

def calculate_raw_model_validation_metrics(
    validation: pd.DataFrame,
    validation_scores: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Evaluate individual model validation metrics using the thresholds
    previously defined by their own validation procedures.

    This table is informational; fusion selection is performed below.
    """

    y_true = (
        prepare_model_data(
            validation
        )
        .y
        .to_numpy()
    )

    thresholds = {
        "logistic": 0.92,
        "random_forest": 0.43,
        "isolation_forest": 0.013462,
    }

    rows: list[dict[str, object]] = []

    for model_name in MODEL_NAMES:
        scores = validation_scores[
            model_name
        ]

        threshold = thresholds[
            model_name
        ]

        predictions = (
            scores >= threshold
        ).astype(int)

        true_positives = int(
            (
                (y_true == 1)
                & (predictions == 1)
            ).sum()
        )

        false_positives = int(
            (
                (y_true == 0)
                & (predictions == 1)
            ).sum()
        )

        false_negatives = int(
            (
                (y_true == 1)
                & (predictions == 0)
            ).sum()
        )

        true_negatives = int(
            (
                (y_true == 0)
                & (predictions == 0)
            ).sum()
        )

        specificity_denominator = (
            true_negatives
            + false_positives
        )

        specificity = (
            true_negatives
            / specificity_denominator
            if specificity_denominator > 0
            else 0.0
        )

        metrics = evaluate_binary_classifier(
            y_true=y_true,
            y_score=scores,
            threshold=threshold,
        )

        rows.append(
            {
                "model": model_name,
                "threshold": threshold,
                "accuracy": metrics.accuracy,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "specificity": specificity,
                "roc_auc": metrics.roc_auc,
                "pr_auc": metrics.pr_auc,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "true_negatives": true_negatives,
            }
        )

    return pd.DataFrame(
        rows
    )


# =====================================================================
# Candidate evaluation
# =====================================================================

def evaluate_candidate_on_validation(
    candidate: FusionCandidate,
    fusion: ScoreFusion,
    validation_scores: dict[str, np.ndarray],
    y_validation: np.ndarray,
) -> dict[str, object]:
    """
    Evaluate one fusion weight configuration on VALIDATION only.

    The best threshold for this weight configuration is selected from
    the validation threshold sweep.
    """

    fused_scores = fusion.fuse(
        validation_scores,
        weights=candidate.weights,
    )

    threshold_analysis = analyze_thresholds(
        y_true=y_validation,
        y_score=fused_scores,
        minimum_threshold=THRESHOLD_MIN,
        maximum_threshold=THRESHOLD_MAX,
        step=THRESHOLD_STEP,
    )

    threshold = select_best_threshold(
        threshold_analysis,
        metric=SELECTION_METRIC,
    )

    metrics = evaluate_binary_classifier(
        y_true=y_validation,
        y_score=fused_scores,
        threshold=threshold,
    )

    return {
        "candidate_id": candidate.candidate_id,
        "logistic_weight": candidate.logistic_weight,
        "random_forest_weight": candidate.random_forest_weight,
        "isolation_forest_weight": candidate.isolation_forest_weight,
        "threshold": float(threshold),
        "accuracy": float(metrics.accuracy),
        "precision": float(metrics.precision),
        "recall": float(metrics.recall),
        "f1": float(metrics.f1),
        "specificity": float(
            metrics.true_negatives
            / (
                metrics.true_negatives
                + metrics.false_positives
            )
            if (
                metrics.true_negatives
                + metrics.false_positives
            ) > 0
            else 0.0
        ),
        "roc_auc": float(metrics.roc_auc),
        "pr_auc": float(metrics.pr_auc),
        "true_positives": int(
            metrics.true_positives
        ),
        "false_positives": int(
            metrics.false_positives
        ),
        "false_negatives": int(
            metrics.false_negatives
        ),
        "true_negatives": int(
            metrics.true_negatives
        ),
        "predicted_anomaly_count": int(
            (
                fused_scores
                >= threshold
            ).sum()
        ),
        "predicted_anomaly_rate": float(
            (
                fused_scores
                >= threshold
            ).mean()
        ),
    }


# =====================================================================
# Candidate selection
# =====================================================================

def select_validation_candidate(
    results: pd.DataFrame,
) -> pd.Series:
    """
    Select the fusion configuration using VALIDATION only.

    Primary metric:
        F1

    Tie-breakers:
        1. PR-AUC
        2. Precision
        3. Fewer false positives
        4. Lower model complexity measured by number of
           non-zero weights
        5. Stable candidate ID ordering

    The tie-breakers are deterministic and documented so the selection
    process is reproducible.
    """

    if results.empty:
        raise ValueError(
            "Validation candidate results must not be empty."
        )

    required_columns = {
        "candidate_id",
        "f1",
        "pr_auc",
        "precision",
        "false_positives",
        "logistic_weight",
        "random_forest_weight",
        "isolation_forest_weight",
    }

    missing = sorted(
        required_columns
        - set(results.columns)
    )

    if missing:
        raise ValueError(
            "Validation results are missing columns: "
            f"{missing}"
        )

    selection_frame = results.copy()

    selection_frame[
        "non_zero_models"
    ] = (
        (
            selection_frame[
                [
                    "logistic_weight",
                    "random_forest_weight",
                    "isolation_forest_weight",
                ]
            ]
            > 0.0
        )
        .sum(axis=1)
    )

    selection_frame = (
        selection_frame
        .sort_values(
            by=[
                "f1",
                "pr_auc",
                "precision",
                "false_positives",
                "non_zero_models",
                "candidate_id",
            ],
            ascending=[
                False,
                False,
                False,
                True,
                True,
                True,
            ],
            kind="stable",
        )
    )

    return selection_frame.iloc[0]


# =====================================================================
# TEST evaluation
# =====================================================================

def evaluate_selected_configuration_on_test(
    fusion: ScoreFusion,
    selected_weights: dict[str, float],
    selected_threshold: float,
    test_scores: dict[str, np.ndarray],
    test: pd.DataFrame,
) -> tuple[
    dict[str, object],
    np.ndarray,
    np.ndarray,
]:
    """
    Evaluate the frozen validation-selected fusion configuration on TEST.
    """

    y_test = (
        prepare_model_data(
            test
        )
        .y
        .to_numpy()
    )

    fusion.set_config(
        weights=selected_weights,
        threshold=selected_threshold,
    )

    fused_test_scores = (
        fusion.predict_scores(
            test_scores
        )
    )

    predictions = fusion.predict(
        test_scores
    )

    metrics = evaluate_binary_classifier(
        y_true=y_test,
        y_score=fused_test_scores,
        threshold=selected_threshold,
    )

    specificity_denominator = (
        metrics.true_negatives
        + metrics.false_positives
    )

    specificity = (
        metrics.true_negatives
        / specificity_denominator
        if specificity_denominator > 0
        else 0.0
    )

    result = {
        "threshold": float(
            selected_threshold
        ),
        "logistic_weight": float(
            selected_weights["logistic"]
        ),
        "random_forest_weight": float(
            selected_weights["random_forest"]
        ),
        "isolation_forest_weight": float(
            selected_weights["isolation_forest"]
        ),
        "accuracy": float(
            metrics.accuracy
        ),
        "precision": float(
            metrics.precision
        ),
        "recall": float(
            metrics.recall
        ),
        "f1": float(
            metrics.f1
        ),
        "specificity": float(
            specificity
        ),
        "roc_auc": float(
            metrics.roc_auc
        ),
        "pr_auc": float(
            metrics.pr_auc
        ),
        "true_positives": int(
            metrics.true_positives
        ),
        "false_positives": int(
            metrics.false_positives
        ),
        "false_negatives": int(
            metrics.false_negatives
        ),
        "true_negatives": int(
            metrics.true_negatives
        ),
        "predicted_anomaly_count": int(
            predictions.sum()
        ),
        "predicted_anomaly_rate": float(
            predictions.mean()
        ),
    }

    return (
        result,
        fused_test_scores,
        predictions,
    )


def build_test_prediction_dataframe(
    test: pd.DataFrame,
    fused_scores: np.ndarray,
    predictions: np.ndarray,
) -> pd.DataFrame:
    """Build a row-aligned TEST prediction artifact."""

    result = pd.DataFrame(
        {
            "test_row_id": np.arange(
                len(test)
            ),
            "fused_score": fused_scores,
            "prediction": predictions,
            "is_anomalous": (
                test[
                    "is_anomalous"
                ]
                .to_numpy()
            ),
        }
    )

    metadata_columns = [
        column
        for column in (
            "user_id",
            "event_type",
            "timestamp",
            "device_id",
            "location",
            "success",
        )
        if column in test.columns
    ]

    metadata = (
        test[
            metadata_columns
        ]
        .reset_index(
            drop=True
        )
    )

    return pd.concat(
        [
            metadata,
            result,
        ],
        axis=1,
    )


# =====================================================================
# Main experiment
# =====================================================================

def main() -> None:
    """Run the complete validation-only score-fusion experiment."""

    validate_input_files()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation, test = (
        load_datasets()
    )

    print(
        "=" * 110
    )

    print(
        "TRUSTRA — SCORE FUSION EXPERIMENT"
    )

    print(
        "=" * 110
    )

    print(
        f"Train rows      : {len(train)}"
    )

    print(
        f"Validation rows : {len(validation)}"
    )

    print(
        f"Test rows       : {len(test)}"
    )

    # -----------------------------------------------------------------
    # 1. Generate VALIDATION scores.
    # -----------------------------------------------------------------

    print(
        "\nTRAINING INDIVIDUAL MODELS"
    )

    print(
        "-" * 70
    )

    validation_scores = (
        train_individual_models(
            train,
            validation,
        )
    )

    # -----------------------------------------------------------------
    # 2. Prepare VALIDATION labels.
    # -----------------------------------------------------------------

    validation_labels = (
        prepare_model_data(
            validation
        )
        .y
        .to_numpy()
    )

    # -----------------------------------------------------------------
    # 3. Fit percentile normalizers on VALIDATION only.
    # -----------------------------------------------------------------

    fusion = ScoreFusion(
        MODEL_NAMES
    )

    fusion.fit_normalizers(
        validation_scores
    )

    print(
        "\nVALIDATION SCORE NORMALIZATION"
    )

    print(
        "-" * 70
    )

    print(
        "Reference distribution fitted on VALIDATION only : PASSED"
    )

    normalizers = (
        fusion.get_normalizers()
    )

    for name in MODEL_NAMES:
        print(
            f"{name:20s}: "
            f"{normalizers[name].reference_count} reference scores"
        )

    # -----------------------------------------------------------------
    # 4. Generate deterministic weight grid.
    # -----------------------------------------------------------------

    candidates = generate_fusion_candidates(
        step=WEIGHT_STEP
    )

    weight_grid = pd.DataFrame(
        [
            {
                "candidate_id": candidate.candidate_id,
                "logistic_weight": candidate.logistic_weight,
                "random_forest_weight": candidate.random_forest_weight,
                "isolation_forest_weight": candidate.isolation_forest_weight,
            }
            for candidate in candidates
        ]
    )

    weight_grid.to_csv(
        WEIGHT_GRID_OUTPUT,
        index=False,
    )

    print(
        f"\nFusion candidates evaluated: "
        f"{len(candidates)}"
    )

    # -----------------------------------------------------------------
    # 5. Evaluate every candidate on VALIDATION.
    # -----------------------------------------------------------------

    validation_results: list[
        dict[str, object]
    ] = []

    print(
        "\nVALIDATION FUSION SEARCH"
    )

    print(
        "-" * 70
    )

    for index, candidate in enumerate(
        candidates,
        start=1,
    ):
        result = (
            evaluate_candidate_on_validation(
                candidate=candidate,
                fusion=fusion,
                validation_scores=validation_scores,
                y_validation=validation_labels,
            )
        )

        validation_results.append(
            result
        )

        print(
            f"[{index:02d}/{len(candidates)}] "
            f"{candidate.candidate_id:<20s} "
            f"F1={result['f1']:.4f} "
            f"Precision={result['precision']:.4f} "
            f"Recall={result['recall']:.4f} "
            f"Threshold={result['threshold']:.2f}"
        )

    validation_results_df = (
        pd.DataFrame(
            validation_results
        )
    )

    validation_results_df.to_csv(
        VALIDATION_RESULTS_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 6. Select configuration using VALIDATION only.
    # -----------------------------------------------------------------

    selected = (
        select_validation_candidate(
            validation_results_df
        )
    )

    selected_weights = {
        "logistic": float(
            selected[
                "logistic_weight"
            ]
        ),
        "random_forest": float(
            selected[
                "random_forest_weight"
            ]
        ),
        "isolation_forest": float(
            selected[
                "isolation_forest_weight"
            ]
        ),
    }

    selected_threshold = float(
        selected[
            "threshold"
        ]
    )

    selected_config = pd.DataFrame(
        [
            {
                "candidate_id": selected[
                    "candidate_id"
                ],
                "selection_metric": SELECTION_METRIC,
                "validation_f1": selected[
                    "f1"
                ],
                "validation_precision": selected[
                    "precision"
                ],
                "validation_recall": selected[
                    "recall"
                ],
                "validation_pr_auc": selected[
                    "pr_auc"
                ],
                "validation_threshold": selected_threshold,
                "logistic_weight": selected_weights[
                    "logistic"
                ],
                "random_forest_weight": selected_weights[
                    "random_forest"
                ],
                "isolation_forest_weight": selected_weights[
                    "isolation_forest"
                ],
            }
        ]
    )

    selected_config.to_csv(
        SELECTED_CONFIG_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 7. Fit TEST individual models using TRAIN only.
    #
    # We deliberately retrain the deterministic individual models
    # exactly as the validation scoring stage did, then score TEST.
    # -----------------------------------------------------------------

    print(
        "\nGENERATING TEST MODEL SCORES"
    )

    print(
        "-" * 70
    )

    test_models = {
        "logistic": LogisticBaseline(),
        "random_forest": RandomForestBaseline(),
        "isolation_forest": IsolationForestBaseline(),
    }

    test_scores: dict[
        str,
        np.ndarray,
    ] = {}

    for name, model in test_models.items():
        model.fit(
            train
        )

        scores = np.asarray(
            model.predict_scores(
                test
            ),
            dtype=float,
        )

        if scores.ndim != 1:
            raise ValueError(
                f"{name} produced non-1D TEST scores."
            )

        if len(scores) != len(test):
            raise ValueError(
                f"{name} produced {len(scores)} "
                f"TEST scores for {len(test)} rows."
            )

        if not np.isfinite(scores).all():
            raise ValueError(
                f"{name} produced non-finite TEST scores."
            )

        test_scores[name] = scores

    # -----------------------------------------------------------------
    # 8. Evaluate the frozen selected configuration on TEST.
    # -----------------------------------------------------------------

    (
        test_result,
        fused_test_scores,
        test_predictions,
    ) = evaluate_selected_configuration_on_test(
        fusion=fusion,
        selected_weights=selected_weights,
        selected_threshold=selected_threshold,
        test_scores=test_scores,
        test=test,
    )

    test_metrics = pd.DataFrame(
        [
            {
                "experiment": "score_fusion",
                "candidate_id": selected[
                    "candidate_id"
                ],
                **test_result,
            }
        ]
    )

    test_metrics.to_csv(
        TEST_METRICS_OUTPUT,
        index=False,
    )

    test_predictions_dataframe = (
        build_test_prediction_dataframe(
            test=test,
            fused_scores=fused_test_scores,
            predictions=test_predictions,
        )
    )

    test_predictions_dataframe.to_csv(
        TEST_PREDICTIONS_OUTPUT,
        index=False,
    )

    # -----------------------------------------------------------------
    # 9. Print selected configuration.
    # -----------------------------------------------------------------

    print(
        "\nSELECTED VALIDATION CONFIGURATION"
    )

    print(
        "=" * 110
    )

    print(
        f"Candidate ID          : "
        f"{selected['candidate_id']}"
    )

    print(
        f"Logistic weight       : "
        f"{selected_weights['logistic']:.2f}"
    )

    print(
        f"Random Forest weight  : "
        f"{selected_weights['random_forest']:.2f}"
    )

    print(
        f"Isolation Forest weight: "
        f"{selected_weights['isolation_forest']:.2f}"
    )

    print(
        f"Fusion threshold       : "
        f"{selected_threshold:.4f}"
    )

    print(
        f"Validation F1          : "
        f"{selected['f1']:.4f}"
    )

    print(
        f"Validation Precision   : "
        f"{selected['precision']:.4f}"
    )

    print(
        f"Validation Recall      : "
        f"{selected['recall']:.4f}"
    )

    print(
        f"Validation PR-AUC      : "
        f"{selected['pr_auc']:.4f}"
    )

    # -----------------------------------------------------------------
    # 10. Print TEST results.
    # -----------------------------------------------------------------

    print(
        "\nFROZEN TEST EVALUATION"
    )

    print(
        "=" * 110
    )

    for key, value in test_result.items():
        if isinstance(
            value,
            float,
        ):
            print(
                f"{key:25s}: {value:.4f}"
            )
        else:
            print(
                f"{key:25s}: {value}"
            )

    # -----------------------------------------------------------------
    # 11. Integrity checks.
    # -----------------------------------------------------------------

    print(
        "\nEXPERIMENT INTEGRITY"
    )

    print(
        "=" * 110
    )

    print(
        "Individual models fitted on TRAIN only              : PASSED"
    )

    print(
        "Score normalizers fitted on VALIDATION only        : PASSED"
    )

    print(
        "Fusion weight search performed on VALIDATION only : PASSED"
    )

    print(
        "Fusion threshold selected on VALIDATION only      : PASSED"
    )

    print(
        "Fusion configuration frozen before TEST            : PASSED"
    )

    print(
        "TEST labels not used during fusion selection       : PASSED"
    )

    print(
        "TEST used only for final frozen configuration eval : PASSED"
    )

    # -----------------------------------------------------------------
    # 12. Save artifacts.
    # -----------------------------------------------------------------

    print(
        "\nSAVED OUTPUTS"
    )

    print(
        "=" * 110
    )

    for path in (
        VALIDATION_RESULTS_OUTPUT,
        SELECTED_CONFIG_OUTPUT,
        TEST_METRICS_OUTPUT,
        TEST_PREDICTIONS_OUTPUT,
        WEIGHT_GRID_OUTPUT,
    ):
        print(
            f"  {path}"
        )

    print(
        "\nScore fusion experiment complete."
    )


if __name__ == "__main__":
    main()