from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.ml.evaluation import (
    ClassificationMetrics,
    evaluate_binary_classifier,
    select_threshold_by_f1,
)
from src.ml.model_data import prepare_model_data
from src.ml.preprocessing import (
    build_preprocessor,
    transform_model_data,
)


@dataclass(frozen=True)
class LogisticBaselineResult:
    """Results from the trained Logistic Regression baseline."""

    validation_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    threshold: float
    feature_names: tuple[str, ...]


class LogisticBaseline:
    """
    TRUSTRA supervised Logistic Regression baseline.

    The preprocessing transformer is fitted only on training data.
    """

    def __init__(
        self,
        *,
        class_weight: str | dict[int, float] | None = "balanced",
        random_state: int = 42,
        max_iter: int = 2000,
    ) -> None:
        self.preprocessor = build_preprocessor()

        self.model = LogisticRegression(
            class_weight=class_weight,
            random_state=random_state,
            max_iter=max_iter,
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
    ) -> "LogisticBaseline":
        """
        Fit preprocessing and Logistic Regression on TRAINING data only.
        """

        training_data = prepare_model_data(
            training_dataframe
        )

        self.pipeline.fit(
            training_data.X,
            training_data.y,
        )

        self.feature_names = tuple(
            str(name)
            for name
            in self.preprocessor.get_feature_names_out()
        )

        self._is_fitted = True

        return self

    def _check_fitted(self) -> None:
        """Ensure the model has been fitted."""

        if not self._is_fitted:
            raise RuntimeError(
                "LogisticBaseline must be fitted before prediction."
            )

    def predict_scores(
        self,
        dataframe: pd.DataFrame,
    ) -> np.ndarray:
        """
        Return anomaly probabilities for class 1.

        These are continuous scores, not final binary decisions.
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

        return scores

    def select_validation_threshold(
        self,
        validation_dataframe: pd.DataFrame,
    ) -> float:
        """
        Select the classification threshold using VALIDATION data.

        The test set is never used here.
        """

        scores = self.predict_scores(
            validation_dataframe
        )

        validation_data = prepare_model_data(
            validation_dataframe
        )

        threshold = select_threshold_by_f1(
            validation_data.y.to_numpy(),
            scores,
        )

        self.threshold = threshold

        return threshold

    def evaluate(
        self,
        dataframe: pd.DataFrame,
        *,
        threshold: float | None = None,
    ) -> ClassificationMetrics:
        """Evaluate the model on a dataset using a frozen threshold."""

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
    ) -> ClassificationMetrics:
        """
        Select threshold on validation data and evaluate validation data.
        """

        threshold = self.select_validation_threshold(
            validation_dataframe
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
        Evaluate TEST data using the already-frozen validation threshold.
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

    def get_coefficients(self) -> pd.DataFrame:
        """
        Return Logistic Regression coefficients mapped to feature names.

        Positive values increase the model's class-1 log-odds;
        negative values decrease them.
        """

        self._check_fitted()

        coefficients = (
            self.model.coef_[0]
        )

        if len(coefficients) != len(
            self.feature_names
        ):
            raise RuntimeError(
                "Coefficient count does not match feature count."
            )

        result = pd.DataFrame(
            {
                "feature": self.feature_names,
                "coefficient": coefficients,
            }
        )

        result["abs_coefficient"] = (
            result["coefficient"].abs()
        )

        return result.sort_values(
            "abs_coefficient",
            ascending=False,
        ).reset_index(drop=True)


def run_logistic_baseline(
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    test_dataframe: pd.DataFrame,
) -> LogisticBaselineResult:
    """
    Run the complete TRUSTRA Logistic Regression baseline experiment.
    """

    model = LogisticBaseline()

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

    return LogisticBaselineResult(
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        threshold=model.threshold,
        feature_names=model.feature_names,
    )