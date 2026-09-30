
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.ml.anomaly_evaluation import (
    AnomalyMetrics,
    analyze_anomaly_thresholds,
    evaluate_anomaly_scores,
    select_best_anomaly_threshold,
)
from src.ml.model_data import prepare_model_data
from src.ml.preprocessing import build_preprocessor


@dataclass(frozen=True)
class IsolationForestBaselineResult:
    """Results from the Isolation Forest experiment."""

    validation_metrics: AnomalyMetrics
    test_metrics: AnomalyMetrics
    threshold: float
    feature_names: tuple[str, ...]


class IsolationForestBaseline:
    """
    TRUSTRA unsupervised Isolation Forest detector.

    Training:
        Only feature data is provided to Isolation Forest.
        Ground-truth anomaly labels are never used during fitting.

    Score convention:
        Higher score = more anomalous.

    Internally, scikit-learn's decision_function has the opposite
    orientation, so this implementation negates that value.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 400,
        max_samples: int | float | str = "auto",
        contamination: str | float = "auto",
        max_features: int | float = 1.0,
        bootstrap: bool = False,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        if n_estimators <= 0:
            raise ValueError(
                "n_estimators must be greater than zero."
            )

        if isinstance(max_samples, (int, float)):
            if max_samples <= 0:
                raise ValueError(
                    "max_samples must be greater than zero."
                )

        if contamination != "auto":
            if not isinstance(
                contamination,
                (int, float),
            ):
                raise ValueError(
                    "contamination must be 'auto' or numeric."
                )

            if not 0.0 < float(contamination) <= 0.5:
                raise ValueError(
                    "contamination must be in (0, 0.5]."
                )

        if max_features <= 0:
            raise ValueError(
                "max_features must be greater than zero."
            )

        self.preprocessor = build_preprocessor()

        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            max_features=max_features,
            bootstrap=bootstrap,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        self.feature_names: tuple[str, ...] = ()
        self.threshold: float | None = None
        self._is_fitted = False

    def fit(
        self,
        training_dataframe: pd.DataFrame,
    ) -> "IsolationForestBaseline":
        """
        Fit preprocessing and Isolation Forest on TRAIN only.

        Ground-truth labels are not supplied to the estimator.
        """

        training_data = prepare_model_data(
            training_dataframe
        )

        self.preprocessor.fit(
            training_data.X
        )

        training_matrix = self.preprocessor.transform(
            training_data.X
        )

        training_matrix = np.asarray(
            training_matrix,
            dtype=np.float64,
        )

        if not np.isfinite(
            training_matrix
        ).all():
            raise RuntimeError(
                "Training matrix contains non-finite values."
            )

        self.model.fit(
            training_matrix
        )

        self.feature_names = tuple(
            str(name)
            for name
            in self.preprocessor.get_feature_names_out()
        )

        self._is_fitted = True

        return self

    def _check_fitted(self) -> None:
        """Ensure the detector has been fitted."""

        if not self._is_fitted:
            raise RuntimeError(
                "IsolationForestBaseline must be fitted before scoring."
            )

    def _transform(
        self,
        dataframe: pd.DataFrame,
    ) -> np.ndarray:
        """Transform model data using the train-fitted preprocessor."""

        self._check_fitted()

        model_data = prepare_model_data(
            dataframe
        )

        matrix = self.preprocessor.transform(
            model_data.X
        )

        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        if not np.isfinite(matrix).all():
            raise RuntimeError(
                "Transformed matrix contains non-finite values."
            )

        return matrix

    def predict_scores(
        self,
        dataframe: pd.DataFrame,
    ) -> np.ndarray:
        """
        Return native TRUSTRA anomaly scores.

        Higher score means more anomalous.
        """

        matrix = self._transform(
            dataframe
        )

        # sklearn defines lower decision_function values as
        # more abnormal. TRUSTRA exposes the opposite direction
        # so that larger score = greater anomaly.
        decision_scores = self.model.decision_function(
            matrix
        )

        anomaly_scores = -np.asarray(
            decision_scores,
            dtype=float,
        )

        if not np.isfinite(
            anomaly_scores
        ).all():
            raise RuntimeError(
                "Isolation Forest produced non-finite scores."
            )

        return anomaly_scores

    def analyze_validation_thresholds(
        self,
        validation_dataframe: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Analyze all meaningful native-score thresholds on validation.
        """

        validation_data = prepare_model_data(
            validation_dataframe
        )

        scores = self.predict_scores(
            validation_dataframe
        )

        return analyze_anomaly_thresholds(
            y_true=validation_data.y.to_numpy(),
            anomaly_scores=scores,
        )

    def select_validation_threshold(
        self,
        validation_dataframe: pd.DataFrame,
        *,
        metric: str = "f1",
    ) -> float:
        """
        Select the anomaly threshold using VALIDATION labels only.
        """

        analysis = (
            self.analyze_validation_thresholds(
                validation_dataframe
            )
        )

        threshold = (
            select_best_anomaly_threshold(
                analysis,
                metric=metric,
            )
        )

        self.threshold = threshold

        return threshold

    def evaluate(
        self,
        dataframe: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> AnomalyMetrics:
        """Evaluate the detector using a native anomaly-score threshold."""

        self._check_fitted()

        model_data = prepare_model_data(
            dataframe
        )

        scores = self.predict_scores(
            dataframe
        )

        if threshold is None:
            if self.threshold is None:
                raise RuntimeError(
                    "No threshold has been selected."
                )

            threshold = self.threshold

        return evaluate_anomaly_scores(
            y_true=model_data.y.to_numpy(),
            anomaly_scores=scores,
            threshold=threshold,
        )

    def evaluate_validation(
        self,
        validation_dataframe: pd.DataFrame,
        *,
        metric: str = "f1",
    ) -> AnomalyMetrics:
        """Select threshold on validation and evaluate validation."""

        threshold = (
            self.select_validation_threshold(
                validation_dataframe,
                metric=metric,
            )
        )

        return self.evaluate(
            validation_dataframe,
            threshold=threshold,
        )

    def evaluate_test(
        self,
        test_dataframe: pd.DataFrame,
    ) -> AnomalyMetrics:
        """
        Evaluate TEST using the already-frozen validation threshold.
        """

        if self.threshold is None:
            raise RuntimeError(
                "Validation threshold must be selected "
                "before test evaluation."
            )

        return self.evaluate(
            test_dataframe,
            threshold=self.threshold,
        )

    def get_model_parameters(self) -> dict[str, object]:
        """Return configured Isolation Forest parameters."""

        return {
            "n_estimators": self.model.n_estimators,
            "max_samples": self.model.max_samples,
            "contamination": self.model.contamination,
            "max_features": self.model.max_features,
            "bootstrap": self.model.bootstrap,
            "random_state": self.model.random_state,
            "n_jobs": self.model.n_jobs,
        }


def run_isolation_forest_baseline(
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    test_dataframe: pd.DataFrame,
) -> IsolationForestBaselineResult:
    """
    Run the complete TRUSTRA Isolation Forest experiment.
    """

    model = IsolationForestBaseline()

    model.fit(
        train_dataframe
    )

    validation_metrics = (
        model.evaluate_validation(
            validation_dataframe
        )
    )

    test_metrics = (
        model.evaluate_test(
            test_dataframe
        )
    )

    if model.threshold is None:
        raise RuntimeError(
            "Validation threshold was not selected."
        )

    return IsolationForestBaselineResult(
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        threshold=model.threshold,
        feature_names=model.feature_names,
    )