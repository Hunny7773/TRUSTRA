from __future__ import annotations

from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from src.data.event import BehavioralEvent


class EventRequest(BaseModel):
    """API representation of one TRUSTRA behavioral event."""

    model_config = ConfigDict(
        extra="forbid"
    )

    user_id: str = Field(
        min_length=1,
        max_length=128,
    )

    event_type: str = Field(
        min_length=1,
        max_length=128,
    )

    timestamp: datetime

    device_id: str = Field(
        min_length=1,
        max_length=128,
    )

    location: str = Field(
        min_length=1,
        max_length=128,
    )

    success: bool

    @field_validator(
        "user_id",
        "event_type",
        "device_id",
        "location",
    )
    @classmethod
    def validate_non_blank(
        cls,
        value: str,
    ) -> str:
        """Reject whitespace-only strings."""

        value = value.strip()

        if not value:
            raise ValueError(
                "Value must not be blank."
            )

        return value

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(
        cls,
        value: datetime,
    ) -> datetime:
        """Require a timezone-aware timestamp."""

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ValueError(
                "timestamp must be timezone-aware."
            )

        return value

    def to_behavioral_event(
        self,
    ) -> BehavioralEvent:
        """Convert API data to the TRUSTRA domain event."""

        return BehavioralEvent(
            user_id=self.user_id,
            event_type=self.event_type,
            timestamp=self.timestamp,
            device_id=self.device_id,
            location=self.location,
            success=self.success,
        )


class RiskAnalysisRequest(BaseModel):
    """Request body for event-level TRUSTRA inference."""

    model_config = ConfigDict(
        extra="forbid"
    )

    event: EventRequest

    history: list[EventRequest] = Field(
        default_factory=list,
        max_length=1000,
    )

    @model_validator(mode="after")
    def validate_history_context(
        self,
    ) -> "RiskAnalysisRequest":
        """
        Enforce temporal and identity integrity.

        Every history event must:
            - belong to the same user as the current event
            - occur strictly before the current event
        """

        current = self.event

        for index, historical_event in enumerate(
            self.history
        ):
            if (
                historical_event.user_id
                != current.user_id
            ):
                raise ValueError(
                    "history event at index "
                    f"{index} belongs to user "
                    f"'{historical_event.user_id}', "
                    f"but current event belongs to "
                    f"'{current.user_id}'."
                )

            if (
                historical_event.timestamp
                >= current.timestamp
            ):
                raise ValueError(
                    "history event at index "
                    f"{index} must occur strictly "
                    "before the current event."
                )

        return self

    def to_domain_objects(
        self,
    ) -> tuple[
        BehavioralEvent,
        list[BehavioralEvent],
    ]:
        """Convert request objects into TRUSTRA events."""

        current_event = (
            self.event.to_behavioral_event()
        )

        history = [
            historical_event.to_behavioral_event()
            for historical_event in self.history
        ]

        return (
            current_event,
            history,
        )


class RiskAnalysisResponse(BaseModel):
    """Structured TRUSTRA hybrid inference response."""

    model_config = ConfigDict(
        extra="forbid"
    )

    user_id: str
    event_type: str
    timestamp: datetime

    ml_anomaly_score: float
    ml_anomalous: bool

    behavioral_score: float
    behavioral_deviation: float
    behavioral_level: str

    hybrid_score: float
    threshold: float
    is_anomalous: bool

    decision: str

    reasons: tuple[str, ...]