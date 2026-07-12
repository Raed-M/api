from __future__ import annotations

from app.schemas import (
    CustomerInput,
    HealthResponse,
    ListResponse,
    ModelMetadataResponse,
    PredictionResponse,
)

EXAMPLE_CUSTOMER = {
    'tenure_months': 12,
    'monthly_charges': 65.5,
    'total_charges': 786.0,
    'support_tickets': 2,
    'contract_type': 'month-to-month',
    'internet_service': 'fiber',
    'has_streaming': True,
}

EXAMPLE_PREDICTION = {
    'id': 'pred_3f9a1c2b4d5e',
    'churn_probability': 0.7321,
    'label': 'churn',
    'threshold': 0.5,
    'model_version': '1.0.0',
    'created_at': '2026-07-12T09:30:00Z',
}

EXAMPLE_MODEL_METADATA = {
    'model_name': 'churn-predictor',
    'version': '1.0.0',
    'trained_at': '2026-06-01T00:00:00Z',
    'target': 'churn',
    'classes': ['no-churn', 'churn'],
    'threshold': 0.5,
    'features': {'tenure_months': 'int', 'monthly_charges': 'float'},
    'metrics': {'accuracy': 0.87, 'f1': 0.81},
}

ROUTES = [
    {
        'method': 'GET',
        'path': '/health',
        'summary': 'Check API and model health',
        'response_model': HealthResponse.__name__,
        'response_schema': HealthResponse.model_json_schema(),
        'example': {
            'status': 'ok',
            'model_loaded': True,
            'model_name': 'churn-predictor',
            'version': '1.0.0',
        },
    },
    {
        'method': 'GET',
        'path': '/v1/model',
        'summary': 'Get metadata about the loaded model',
        'response_model': ModelMetadataResponse.__name__,
        'response_schema': ModelMetadataResponse.model_json_schema(),
        'example': {'data': EXAMPLE_MODEL_METADATA},
    },
    {
        'method': 'POST',
        'path': '/v1/predictions',
        'summary': 'Create a churn prediction for a single customer',
        'request_model': CustomerInput.__name__,
        'request_schema': CustomerInput.model_json_schema(),
        'response_model': PredictionResponse.__name__,
        'response_schema': PredictionResponse.model_json_schema(),
        'example': {
            'request': {'customer': EXAMPLE_CUSTOMER},
            'response': {'data': EXAMPLE_PREDICTION},
        },
    },
    {
        'method': 'POST',
        'path': '/v1/predictions:batch',
        'summary': 'Create churn predictions for a batch of up to 100 customers',
        'request_model': f'list[{CustomerInput.__name__}]',
        'request_schema': {'type': 'array', 'items': CustomerInput.model_json_schema(), 'maxItems': 100},
        'response_model': f'list[{PredictionResponse.__name__}]',
        'response_schema': {'type': 'array', 'items': PredictionResponse.model_json_schema()},
        'example': {
            'request': [{'customer': EXAMPLE_CUSTOMER}],
            'response': {'data': [EXAMPLE_PREDICTION]},
        },
    },
    {
        'method': 'GET',
        'path': '/v1/predictions/{prediction_id}',
        'summary': 'Retrieve a previously created prediction by id',
        'response_model': PredictionResponse.__name__,
        'response_schema': PredictionResponse.model_json_schema(),
        'example': {'data': EXAMPLE_PREDICTION},
    },
    {
        'method': 'GET',
        'path': '/v1/predictions',
        'summary': 'List predictions with optional pagination and label filtering',
        'query_params': {
            'limit': 'int, default 20, must be >= 1',
            'offset': 'int, default 0, must be >= 0',
            'label': 'string, optional filter on prediction label',
        },
        'response_model': ListResponse.__name__,
        'response_schema': ListResponse.model_json_schema(),
        'example': {
            'data': [EXAMPLE_PREDICTION],
            'pagination': {'limit': 20, 'offset': 0, 'total': 1},
        },
    },
    {
        'method': 'DELETE',
        'path': '/v1/predictions/{prediction_id}',
        'summary': 'Delete a prediction by id',
        'response_model': None,
        'example': None,
    },
    {
        'method': 'GET',
        'path': '/docs',
        'summary': 'This documentation listing',
        'response_model': None,
        'example': None,
    },
]


def build_docs() -> dict:
    return {'routes': ROUTES}
