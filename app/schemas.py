from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator


class CustomerInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    tenure_months: int = Field(..., ge=0, le=72)
    monthly_charges: float = Field(..., ge=15, le=120)
    total_charges: float = Field(..., ge=0, le=10000)
    support_tickets: int = Field(..., ge=0, le=10)
    contract_type: Literal['month-to-month', 'one-year', 'two-year']
    internet_service: Literal['dsl', 'fiber', 'none']
    has_streaming: bool


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    customer: CustomerInput


class PredictionResponse(BaseModel):
    id: str
    churn_probability: float
    label: str
    threshold: float
    model_version: str
    created_at: datetime


class ModelMetadataResponse(BaseModel):
    model_name: str
    version: str
    trained_at: str
    target: str
    classes: list[str]
    threshold: float
    features: dict[str, Any]
    metrics: dict[str, float]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    version: str | None = None


class Pagination(BaseModel):
    limit: int
    offset: int
    total: int


class ListResponse(BaseModel):
    data: list[PredictionResponse]
    pagination: Pagination


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str


class ErrorEnvelope(BaseModel):
    error: dict[str, Any]
