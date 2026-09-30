from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.ml.evaluation import (
    ClassificationMetrics,
    evaluate_binary_classifier,
)
from src.ml.model_data import prepare_model_data
from src.ml.preprocessing import build_preprocessor
from src.ml.threshold_analysis import (
    analyze_thresholds,
    select_best_threshold,
)


@dataclass(frozen=True)
class RandomForestBaselineResult:
    """Results from the Random Forest baseline experiment."""

    validation_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    threshold: float
    feature_names: tuple[str, ...]


class RandomForestBaseline:
    """
    TRUSTRA supervised Random Forest baseline.

    Design:
        - preprocessing is fitted on training data only
        - class imbalance is handled with balanced_subsample
        - predictions are continuous anomaly probabilities
        - threshold selection is performed on validation data only
        - test evaluation uses the frozen validation threshold
    """

    def __init__(
        self,
        *,
        n_estimators: int = 400,
        max_depth: int | None = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: str | int | float | None = "sqrt",
        class_weight: str | dict[int, float] | None = (
            "balanced_subsample"
        ),
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        if n_estimators <= 0:
            raise ValueError(
                "n_estimators must be greater than zero."
            )

        if max_depth is not None and max_depth <= 0:
            raise ValueError(
                "max_depth must be greater than zero or None."
            )

        if min_samples_split < 2:
            raise ValueError(
                "min_samples_split must be at least 2."
            )

        if min_samples_leaf < 1:
            raise ValueError(
                "min_samples_leaf must be at least 1."
            )

        self.preprocessor = build_preprocessor()

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            criterion="gini",
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            class_weight=class_weight,
            bootstrap=True,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        self.pipeline = Pipeline(
            steps=[
                ("preprocessor", self.preprocessor),
                ("classifier", self.model),
            ]
        )

        self.feature_names: tuple[str, ...] = ()
        self.threshold: float | None = None
        self._is_fitted = False

    def fit(
        self,
        training_dataframe: pd.DataFrame,
    ) -> RandomForestBaseline:
        """Fit preprocessing and Random Forest on training data only."""

        training_data = prepare_model_data(
            training_dataframe
        )

        self.pipeline.fit(
            training_data.X,
            training_data.y,
        )

        fitted_preprocessor = (
            self.pipeline.named_steps["preprocessor"]
        )

        self.feature_names = tuple(
            str(name)
            for name in fitted_preprocessor.get_feature_names_out()
        )

        self._is_fitted = True

        return self

    def _check_fitted(self) -> None:
        """Ensure the model has been fitted."""

        if not self._is_fitted:
            raise RuntimeError(
                "RandomForestBaseline must be fitted before prediction."
            )

    def predict_scores(
        self,
        dataframe: pd.DataFrame,
    ) -> np.ndarray:
        """
        Return continuous anomaly probabilities for class 1.
        """

        self._check_fitted()

        model_data = prepare_model_data(
            dataframe
        )

        scores = self.pipeline.predict_proba(
            model_data.X
        )[:, 1]

        scores = np.asarray(
            scores,
            dtype=float,
        )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                "Model produced non-finite prediction scores."
            )

        if np.any(scores < 0.0) or np.any(scores > 1.0):
            raise RuntimeError(
                "Model produced invalid probability scores."
            )

        return scores

    def analyze_validation_thresholds(
        self,
        validation_dataframe: pd.DataFrame,
        *,
        minimum_threshold: float = 0.05,
        maximum_threshold: float = 0.95,
        step: float = 0.01,
    ) -> pd.DataFrame:
        """
        Analyze threshold behavior on validation data only.
        """

        validation_data = prepare_model_data(
            validation_dataframe
        )

        scores = self.predict_scores(
            validation_dataframe
        )

        return analyze_thresholds(
            y_true=validation_data.y.to_numpy(),
            y_score=scores,
            minimum_threshold=minimum_threshold,
            maximum_threshold=maximum_threshold,
            step=step,
        )

    def select_validation_threshold(
        self,
        validation_dataframe: pd.DataFrame,
        *,
        minimum_threshold: float = 0.05,
        maximum_threshold: float = 0.95,
        step: float = 0.01,
        metric: str = "f1",
    ) -> float:
        """
        Select and freeze the operating threshold from validation data.
        """

        analysis = self.analyze_validation_thresholds(
            validation_dataframe,
            minimum_threshold=minimum_threshold,
            maximum_threshold=maximum_threshold,
            step=step,
        )

        threshold = select_best_threshold(
            analysis,
            metric=metric,
        )

        self.threshold = threshold

        return threshold

    def evaluate(
        self,
        dataframe: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> ClassificationMetrics:
        """Evaluate one split using a specified/frozen threshold."""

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

        return evaluate_binary_classifier(
            y_true=model_data.y.to_numpy(),
            y_score=scores,
            threshold=threshold,
        )

    def evaluate_validation(
        self,
        validation_dataframe: pd.DataFrame,
        *,
        metric: str = "f1",
    ) -> ClassificationMetrics:
        """
        Select the validation threshold and evaluate validation data.
        """

        threshold = self.select_validation_threshold(
            validation_dataframe,
            metric=metric,
        )

        return self.evaluate(
            validation_dataframe,
            threshold=threshold,
        )

    def evaluate_test(
        self,
        test_dataframe: pd.DataFrame,
    ) -> ClassificationMetrics:
        """
        Evaluate test data using the frozen validation threshold.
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

    def get_feature_importances(self) -> pd.DataFrame:
        """
        Return impurity-based Random Forest feature importances.
        """

        self._check_fitted()

        classifier = (
            self.pipeline.named_steps["classifier"]
        )

        importances = np.asarray(
            classifier.feature_importances_,
            dtype=float,
        )

        if len(importances) != len(
            self.feature_names
        ):
            raise RuntimeError(
                "Feature-importance count does not match "
                "feature-name count."
            )

        result = pd.DataFrame(
            {
                "feature": self.feature_names,
                "importance": importances,
            }
        )

        return result.sort_values(
            by="importance",
            ascending=False,
        ).reset_index(drop=True)

    def get_model_parameters(self) -> dict[str, object]:
        """Return the configured Random Forest parameters."""

        return {
            "n_estimators": self.model.n_estimators,
            "criterion": self.model.criterion,
            "max_depth": self.model.max_depth,
            "min_samples_split": self.model.min_samples_split,
            "min_samples_leaf": self.model.min_samples_leaf,
            "max_features": self.model.max_features,
            "class_weight": self.model.class_weight,
            "bootstrap": self.model.bootstrap,
            "random_state": self.model.random_state,
            "n_jobs": self.model.n_jobs,
        }


def run_random_forest_baseline(
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    test_dataframe: pd.DataFrame,
) -> RandomForestBaselineResult:
    """
    Run the complete Random Forest baseline experiment.
    """

    model = RandomForestBaseline()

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
            "Threshold was not selected."
        )

    return RandomForestBaselineResult(
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        threshold=model.threshold,
        feature_names=model.feature_names,
    )