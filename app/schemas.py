from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict


class CustomerInput(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={
            'examples': [
                {
                    'tenure_months': 12,
                    'monthly_charges': 65.5,
                    'total_charges': 786.0,
                    'support_tickets': 2,
                    'contract_type': 'month-to-month',
                    'internet_service': 'fiber',
                    'has_streaming': True,
                }
            ]
        },
    )

    tenure_months: int = Field(..., ge=0, le=72, description='Number of months the customer has held an active contract.')
    monthly_charges: float = Field(..., ge=15, le=120, description='Recurring monthly charge in USD.')
    total_charges: float = Field(..., ge=0, le=10000, description='Cumulative charges billed to the customer to date, in USD.')
    support_tickets: int = Field(..., ge=0, le=10, description='Number of support tickets opened by the customer.')
    contract_type: Literal['month-to-month', 'one-year', 'two-year'] = Field(..., description='The customer\'s current contract term.')
    internet_service: Literal['dsl', 'fiber', 'none'] = Field(..., description='Type of internet service the customer subscribes to.')
    has_streaming: bool = Field(..., description='Whether the customer is subscribed to a streaming add-on.')


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra='forbid',
        json_schema_extra={
            'examples': [
                {
                    'customer': {
                        'tenure_months': 12,
                        'monthly_charges': 65.5,
                        'total_charges': 786.0,
                        'support_tickets': 2,
                        'contract_type': 'month-to-month',
                        'internet_service': 'fiber',
                        'has_streaming': True,
                    }
                }
            ]
        },
    )

    customer: CustomerInput


class PredictionResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'id': 'pred_40b33f1c16ca',
                    'churn_probability': 0.67879028756949,
                    'label': 'churned',
                    'threshold': 0.5,
                    'model_version': '1.0.0',
                    'created_at': '2026-07-13T06:19:27Z',
                }
            ]
        }
    )

    id: str = Field(..., description='Unique identifier of the prediction.')
    churn_probability: float = Field(..., description='Predicted probability of churn, between 0 and 1.')
    label: str = Field(..., description="Predicted class label, either 'churned' or 'retained'.")
    threshold: float = Field(..., description='Decision threshold used to derive the label from the probability.')
    model_version: str = Field(..., description='Version of the model that produced the prediction.')
    created_at: datetime = Field(..., description='Timestamp the prediction was created, in UTC.')


class PredictionEnvelope(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'data': {
                        'id': 'pred_40b33f1c16ca',
                        'churn_probability': 0.67879028756949,
                        'label': 'churned',
                        'threshold': 0.5,
                        'model_version': '1.0.0',
                        'created_at': '2026-07-13T06:19:27Z',
                    }
                }
            ]
        }
    )

    data: PredictionResponse


class BatchPredictionEnvelope(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'data': [
                        {
                            'id': 'pred_55233b75afe3',
                            'churn_probability': 0.07514092888743461,
                            'label': 'retained',
                            'threshold': 0.5,
                            'model_version': '1.0.0',
                            'created_at': '2026-07-13T06:19:27Z',
                        },
                        {
                            'id': 'pred_719a0ebe5216',
                            'churn_probability': 0.912653892584909,
                            'label': 'churned',
                            'threshold': 0.5,
                            'model_version': '1.0.0',
                            'created_at': '2026-07-13T06:19:27Z',
                        },
                    ]
                }
            ]
        }
    )

    data: list[PredictionResponse]


class ModelMetadataResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'model_name': 'churn-rf',
                    'version': '1.0.0',
                    'trained_at': '2026-07-12T11:03:54.615380+00:00',
                    'target': 'churned',
                    'classes': ['retained', 'churned'],
                    'threshold': 0.5,
                    'features': {
                        'tenure_months': {'type': 'int', 'min': 0, 'max': 72},
                        'monthly_charges': {'type': 'float', 'min': 15, 'max': 120},
                        'total_charges': {'type': 'float', 'min': 0, 'max': 10000},
                        'support_tickets': {'type': 'int', 'min': 0, 'max': 10},
                        'contract_type': {'type': 'enum', 'values': ['month-to-month', 'one-year', 'two-year']},
                        'internet_service': {'type': 'enum', 'values': ['dsl', 'fiber', 'none']},
                        'has_streaming': {'type': 'bool'},
                    },
                    'metrics': {'accuracy': 0.7412, 'roc_auc': 0.7899},
                }
            ]
        }
    )

    model_name: str
    version: str
    trained_at: str
    target: str
    classes: list[str]
    threshold: float
    features: dict[str, Any]
    metrics: dict[str, float]


class ModelMetadataEnvelope(BaseModel):
    data: ModelMetadataResponse


class HealthResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'status': 'ok',
                    'model_loaded': True,
                    'model_name': 'churn-rf',
                    'version': '1.0.0',
                }
            ]
        }
    )

    status: str = Field(..., description="'ok' when the model is loaded, 'degraded' otherwise.")
    model_loaded: bool = Field(..., description='Whether the churn model has been loaded successfully.')
    model_name: str | None = Field(None, description='Name of the loaded model, if any.')
    version: str | None = Field(None, description='Version of the loaded model, if any.')


class Pagination(BaseModel):
    limit: int
    offset: int
    total: int


class ListResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'data': [
                        {
                            'id': 'pred_40b33f1c16ca',
                            'churn_probability': 0.67879028756949,
                            'label': 'churned',
                            'threshold': 0.5,
                            'model_version': '1.0.0',
                            'created_at': '2026-07-13T06:19:27Z',
                        }
                    ],
                    'pagination': {'limit': 10, 'offset': 0, 'total': 1},
                }
            ]
        }
    )

    data: list[PredictionResponse]
    pagination: Pagination


class ErrorDetail(BaseModel):
    field: str | None = None
    message: str


class ErrorEnvelope(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'error': {
                        'code': 'NOT_FOUND',
                        'message': 'Prediction pred_doesnotexist was not found',
                        'details': [],
                    }
                }
            ]
        }
    )

    error: dict[str, Any]


class RootResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {'message': 'Welcome to the Churn Prediction API. Use /docs for API documentation.'}
            ]
        }
    )

    message: str
