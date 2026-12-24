from datetime import datetime, timezone
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class UserCreate(BaseModel):
    external_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    email: str | None = Field(default=None, max_length=320)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        if value is not None and ("@" not in value or "." not in value.rsplit("@", 1)[-1]):
            raise ValueError("email must be a valid email address")
        return value


class UserUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    email: str | None = Field(default=None, max_length=320)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        if value is not None and ("@" not in value or "." not in value.rsplit("@", 1)[-1]):
            raise ValueError("email must be a valid email address")
        return value
    status: Literal["active", "inactive"] | None = None


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    external_id: str
    name: str
    email: str | None
    status: str
    created_at: datetime
    last_seen_at: datetime | None


class UserListResponse(BaseModel):
    items: list[UserResponse]
    page: int
    page_size: int
    total: int


class EventCreate(BaseModel):
    user_external_id: str = Field(min_length=1, max_length=128)
    external_event_id: str | None = Field(default=None, max_length=255)
    source: str = Field(default="api", min_length=1, max_length=64)
    event_type: str = Field(min_length=1, max_length=64)
    timestamp: datetime
    device_id: str | None = Field(default=None, max_length=255)
    ip_address: str | None = Field(default=None, max_length=64)
    country: str | None = Field(default=None, max_length=100)
    region: str | None = Field(default=None, max_length=150)
    city: str | None = Field(default=None, max_length=150)
    success: bool
    payload: dict | None = None

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamp must include a timezone offset")
        return value.astimezone(timezone.utc)


class EventResponse(BaseModel):
    id: UUID
    user_external_id: str
    external_event_id: str | None
    source: str
    event_type: str
    timestamp: datetime
    device_id: str | None
    ip_address: str | None
    country: str | None
    region: str | None
    city: str | None
    success: bool
    payload: dict | None
    ingested_at: datetime
    assessment: dict | None = None
    analysis_status: str | None = None
    analysis_attempts: int = 0
    analysis_detail: str | None = None


class EventListResponse(BaseModel):
    items: list[EventResponse]
    page: int
    page_size: int
    total: int
