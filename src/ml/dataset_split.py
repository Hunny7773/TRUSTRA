from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import pandas as pd


DEFAULT_TIMESTAMP_COLUMN: Final[str] = "timestamp"


@dataclass(frozen=True)
class DatasetSplits:
    """
    Immutable container for chronological ML dataset splits.

    The three partitions are:
        train      : events before train_end
        validation : events from train_end up to validation_end
        test       : events from validation_end onward
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    @property
    def total_rows(self) -> int:
        """Return the total number of rows across all splits."""
        return len(self.train) + len(self.validation) + len(self.test)


def _parse_timestamp_boundary(
    value: str | pd.Timestamp,
    name: str,
) -> pd.Timestamp:
    """Convert a split boundary into a validated pandas timestamp."""

    try:
        boundary = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a valid timestamp."
        ) from exc

    if pd.isna(boundary):
        raise ValueError(
            f"{name} must not be NaT."
        )

    return boundary


def _validate_timestamp_compatibility(
    timestamps: pd.Series,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> None:
    """
    Validate timestamp values and ensure timezone compatibility.

    Naive timestamps must be used with naive boundaries.
    Timezone-aware timestamps must be compatible with the boundaries.
    """

    if timestamps.isna().any():
        missing_count = int(timestamps.isna().sum())
        raise ValueError(
            f"Timestamp column contains {missing_count} missing value(s)."
        )

    series_timezone = getattr(timestamps.dt, "tz", None)

    train_timezone = train_end.tz
    validation_timezone = validation_end.tz

    if series_timezone is None:
        if train_timezone is not None or validation_timezone is not None:
            raise ValueError(
                "Timestamp column is timezone-naive, but split boundaries "
                "are timezone-aware."
            )
        return

    if train_timezone is None or validation_timezone is None:
        raise ValueError(
            "Timestamp column is timezone-aware, but one or more split "
            "boundaries are timezone-naive."
        )


def chronological_split(
    dataframe: pd.DataFrame,
    train_end: str | pd.Timestamp,
    validation_end: str | pd.Timestamp,
    timestamp_column: str = DEFAULT_TIMESTAMP_COLUMN,
) -> DatasetSplits:
    """
    Split an event dataset chronologically without shuffling.

    Boundary semantics:

        train:
            timestamp < train_end

        validation:
            train_end <= timestamp < validation_end

        test:
            timestamp >= validation_end

    This function:
        - never shuffles data,
        - converts timestamps safely,
        - rejects missing timestamps,
        - rejects invalid boundaries,
        - preserves every row exactly once,
        - uses a stable chronological sort,
        - does not mutate the caller's DataFrame.

    Parameters
    ----------
    dataframe:
        Source event-level ML dataset.

    train_end:
        Exclusive upper boundary of the training period.

    validation_end:
        Exclusive upper boundary of the validation period and
        inclusive lower boundary of the test period.

    timestamp_column:
        Name of the timestamp column.

    Returns
    -------
    DatasetSplits
        Train, validation, and test DataFrames.

    Raises
    ------
    TypeError
        If dataframe is not a pandas DataFrame.

    ValueError
        If the dataframe, timestamp column, timestamps, or boundaries
        are invalid, or if any split is empty.
    """

    # ---------------------------------------------------------
    # Basic input validation
    # ---------------------------------------------------------
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError(
            "dataframe must be a pandas DataFrame."
        )

    if dataframe.empty:
        raise ValueError(
            "dataframe cannot be empty."
        )

    if not timestamp_column:
        raise ValueError(
            "timestamp_column cannot be empty."
        )

    if timestamp_column not in dataframe.columns:
        raise ValueError(
            f"Missing timestamp column: {timestamp_column}"
        )

    # ---------------------------------------------------------
    # Parse and validate boundaries
    # ---------------------------------------------------------
    train_end_timestamp = _parse_timestamp_boundary(
        train_end,
        "train_end",
    )

    validation_end_timestamp = _parse_timestamp_boundary(
        validation_end,
        "validation_end",
    )

    if validation_end_timestamp <= train_end_timestamp:
        raise ValueError(
            "validation_end must be later than train_end."
        )

    # ---------------------------------------------------------
    # Work on a copy so caller's DataFrame is never modified.
    # ---------------------------------------------------------
    result = dataframe.copy(deep=True)

    # ---------------------------------------------------------
    # Parse timestamps.
    # ---------------------------------------------------------
    result[timestamp_column] = pd.to_datetime(
        result[timestamp_column],
        errors="coerce",
    )

    _validate_timestamp_compatibility(
        result[timestamp_column],
        train_end_timestamp,
        validation_end_timestamp,
    )

    # ---------------------------------------------------------
    # Chronological stable ordering.
    #
    # Stable sorting means that rows sharing the same timestamp
    # retain their original relative ordering.
    # ---------------------------------------------------------
    result = (
        result
        .sort_values(
            by=timestamp_column,
            kind="stable",
        )
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------
    # Create non-overlapping temporal masks.
    # ---------------------------------------------------------
    train_mask = (
        result[timestamp_column] < train_end_timestamp
    )

    validation_mask = (
        (result[timestamp_column] >= train_end_timestamp)
        & (result[timestamp_column] < validation_end_timestamp)
    )

    test_mask = (
        result[timestamp_column] >= validation_end_timestamp
    )

    # ---------------------------------------------------------
    # Materialize splits.
    # ---------------------------------------------------------
    train = result.loc[train_mask].reset_index(drop=True)
    validation = result.loc[validation_mask].reset_index(drop=True)
    test = result.loc[test_mask].reset_index(drop=True)

    # ---------------------------------------------------------
    # Validate that every partition contains data.
    # ---------------------------------------------------------
    if train.empty:
        raise ValueError(
            "Training split is empty."
        )

    if validation.empty:
        raise ValueError(
            "Validation split is empty."
        )

    if test.empty:
        raise ValueError(
            "Test split is empty."
        )

    # ---------------------------------------------------------
    # Defensive integrity check:
    # every source row must belong to exactly one partition.
    # ---------------------------------------------------------
    if (
        len(train)
        + len(validation)
        + len(test)
        != len(result)
    ):
        raise RuntimeError(
            "Chronological split lost or duplicated rows."
        )

    return DatasetSplits(
        train=train,
        validation=validation,
        test=test,
    )